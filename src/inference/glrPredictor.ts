import { ActiveAccelerator, OrtGlrSession, initOrtRuntime } from './ortGlrRunner';
import {
  CropRoi,
  buildInitialCenteredRoi,
  buildRoiFromLandmarks,
  buildSquareRoiFromBox,
  drawRoiToCanvas,
  extractRoiNormalizedNhwc,
  extractRoiRgba,
  mapRoiToImageCoords,
} from './roi';
import { WgslGlrSession, type WgslModelPlan } from './wgsl/wgslGlrRunner';

export interface GlrCreateOptions {
  preferWebGpu: boolean;
  validationImage?: HTMLImageElement | null;
  wgslPlan?: WgslModelPlan | null;
  wgslWeights?: Uint8Array | null;
  sharedGpuDevice?: GPUDevice | null;
  wasmBaseUrl?: string;
  loadOnnxBytes: () => Promise<Uint8Array>;
}

export interface GlrPrediction {
  /** 729 landmarks in full-image pixel coordinates, flat `[x0, y0, x1, y1, ...]`. */
  imageCoords: Float32Array;
  /** 729 landmarks in 448x448 ROI pixel coordinates. */
  roiCoords: Float32Array;
  /** Per-landmark isotropic pixel standard deviation in full-image pixels. */
  imageSigmas: Float32Array;
  /** Per-landmark ROI-normalized sigma (`sigma_roi / 448`). */
  normalizedSigmas: Float32Array;
  /** Median normalized sigma across in-frame landmarks (lower = higher confidence). */
  medianNormalizedSigma: number;
  /** ROI used for this inference pass. */
  roi: CropRoi;
  /** True when tracking confidence passes threshold. */
  valid: boolean;
  /** Inference duration in milliseconds. */
  inferenceMs: number;
}

interface NativeFaceDetector {
  detect(source: ImageBitmapSource): Promise<Array<{ boundingBox: DOMRectReadOnly }>>;
}

const GLR_INPUT_SIZE = 448;
const GLR_NUM_LANDMARKS = 729;
const GLR_EXPANSION = 0.2;
const LOST_TRACK_SIGMA_THRESHOLD = 0.11;
const BOOTSTRAP_REFINE_SIGMA_THRESHOLD = 0.28;

/**
 * Browser-side runner for Google's GLR v4 (`glr_head_small` / ViT Edge XXS).
 *
 * Primary WebGPU path: Zero-dependency static-graph Pure WGSL FP16 engine
 * (`WgslGlrSession` — about 130 dispatches in 1 GPUCommandEncoder + 1 GPUComputePassEncoder,
 * zero WASM/JSPI, zero per-frame allocations).
 * Fallback path: ONNX Runtime Web (WebGPU -> WASM SIMD) for devices without `shader-f16`.
 */
export class GlrPredictor {
  private readonly wgslSession: WgslGlrSession | null;
  private readonly ortSession: OrtGlrSession | null;
  readonly accelerator: ActiveAccelerator;
  readonly fullyAccelerated: boolean;
  readonly backendLabel: string;
  readonly shortBadgeLabel: string;
  readonly fallbackReason: string | null;

  private readonly scratchCanvas: HTMLCanvasElement;
  private readonly scratchCtx: CanvasRenderingContext2D;
  private readonly inputNchw = new Float32Array(3 * GLR_INPUT_SIZE * GLR_INPUT_SIZE);

  private readonly imageCoords = new Float32Array(GLR_NUM_LANDMARKS * 2);
  private readonly roiCoords = new Float32Array(GLR_NUM_LANDMARKS * 2);
  private readonly imageSigmas = new Float32Array(GLR_NUM_LANDMARKS);
  private readonly normalizedSigmas = new Float32Array(GLR_NUM_LANDMARKS);
  private readonly sigmaScratch = new Float32Array(GLR_NUM_LANDMARKS);

  private trackedRoi: CropRoi | null = null;
  private faceDetector: NativeFaceDetector | null = null;
  private consecutiveLowConf = 0;

  private constructor(
    wgslSession: WgslGlrSession | null,
    ortSession: OrtGlrSession | null,
    accelerator: ActiveAccelerator,
    backendLabel: string,
    shortBadgeLabel: string,
    fallbackReason: string | null
  ) {
    this.wgslSession = wgslSession;
    this.ortSession = ortSession;
    this.accelerator = accelerator;
    this.fullyAccelerated = accelerator === 'webgpu';
    this.backendLabel = backendLabel;
    this.shortBadgeLabel = shortBadgeLabel;
    this.fallbackReason = fallbackReason;

    this.scratchCanvas = document.createElement('canvas');
    this.scratchCanvas.width = GLR_INPUT_SIZE;
    this.scratchCanvas.height = GLR_INPUT_SIZE;
    const ctx = this.scratchCanvas.getContext('2d', {
      alpha: false,
      willReadFrequently: !wgslSession,
    });
    if (!ctx) throw new Error('Failed to create 2D canvas context for GLR ROI crop');
    ctx.imageSmoothingQuality = 'low';
    this.scratchCtx = ctx;

    const win = window as unknown as { FaceDetector?: new (opts?: object) => NativeFaceDetector };
    if (typeof win.FaceDetector === 'function') {
      try {
        this.faceDetector = new win.FaceDetector({ fastMode: true, maxDetectedFaces: 1 });
      } catch {
        this.faceDetector = null;
      }
    }
  }

  get zeroCopyVideoActive(): boolean {
    return Boolean(this.wgslSession) || Boolean(this.ortSession?.gpuNormActive);
  }

  private get modelInputSize(): number {
    return this.wgslSession?.inputSize ?? this.ortSession?.inputSize ?? GLR_INPUT_SIZE;
  }

  static async create(opts: GlrCreateOptions): Promise<GlrPredictor> {
    const {
      preferWebGpu,
      validationImage,
      wgslPlan,
      wgslWeights,
      sharedGpuDevice,
      wasmBaseUrl,
      loadOnnxBytes,
    } = opts;
    const notes: string[] = [];

    // 1. Primary path: Zero-WASM Static-Graph Pure WGSL WebGPU FP16 Engine (1 compute pass, 0 allocations)
    if (preferWebGpu && wgslPlan && wgslWeights) {
      let wgsl: WgslGlrSession | null = null;
      try {
        wgsl = await WgslGlrSession.create(wgslPlan, wgslWeights, sharedGpuDevice);
        const candidate = new GlrPredictor(
          wgsl,
          null,
          'webgpu',
          `Pure WGSL FP16 (${wgsl.dispatchCount} ops)`,
          'WGSL FP16',
          'Zero-WASM 1-Pass GPU OK'
        );
        await candidate.runWarmupSelfTest(validationImage);
        return candidate;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        console.warn('[GLR] Pure WGSL WebGPU failed, falling back to ORT:', err);
        notes.push(`WGSL: ${msg}`);
        await wgsl?.dispose();
      }
    }

    // 2. Fallback path: ONNX Runtime Web (WebGPU -> multi-threaded WASM SIMD)
    const [onnxBytes, caps] = await Promise.all([
      loadOnnxBytes(),
      initOrtRuntime(preferWebGpu, wasmBaseUrl),
    ]);
    const isIos =
      /iPhone|iPad|iPod/i.test(navigator.userAgent) ||
      (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
    const hw = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 1;
    const wasmFallbackThreads = caps.crossOriginIsolated
      ? Math.min(isIos ? 2 : caps.isMobile ? 4 : 8, Math.max(2, hw))
      : 1;
    const wasmTag = `WASM ${wasmFallbackThreads}T`;
    const envTag = `coi=${caps.crossOriginIsolated ? 1 : 0} jspi=${caps.jspi ? 1 : 0} thr=${wasmFallbackThreads} gpu=${caps.webgpu ? 1 : 0} f16=${caps.shaderF16 ? 1 : 0}`;

    const attempts: Array<{
      provider: ActiveAccelerator;
      graphCapture: boolean;
      label: string;
      shortLabel: string;
    }> = [];

    if (preferWebGpu && caps.webgpu) {
      if (!isIos) {
        attempts.push({
          provider: 'webgpu',
          graphCapture: true,
          label: caps.shaderF16 ? 'ORT WebGPU FP16 (GC)' : 'ORT WebGPU (GC)',
          shortLabel: 'WebGPU GC',
        });
      }
      attempts.push({
        provider: 'webgpu',
        graphCapture: false,
        label: caps.shaderF16 ? 'ORT WebGPU FP16 NHWC' : 'ORT WebGPU NHWC',
        shortLabel: caps.shaderF16 ? 'WebGPU NHWC' : 'WebGPU',
      });
    } else if (preferWebGpu) {
      notes.push('WebGPU unavailable');
    }

    attempts.push({
      provider: 'wasm',
      graphCapture: false,
      label: `ORT ${wasmTag}`,
      shortLabel: wasmTag,
    });

    for (const attempt of attempts) {
      let session: OrtGlrSession;
      try {
        session = await OrtGlrSession.create(
          onnxBytes,
          attempt.provider,
          attempt.graphCapture,
          wasmBaseUrl
        );
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        console.warn(`[GLR] ${attempt.label} session init failed:`, err);
        notes.push(`${attempt.label}: ${msg}`);
        continue;
      }

      const diagSummary =
        notes.length > 0
          ? `[${envTag}] ${notes.join(' | ')}`
          : attempt.provider === 'wasm'
            ? `[${envTag}]`
            : attempt.graphCapture
              ? `[${envTag}] GraphCapture OK`
              : `[${envTag}] Native GPU OK`;

      const candidate = new GlrPredictor(
        null,
        session,
        attempt.provider,
        attempt.label,
        attempt.shortLabel,
        diagSummary
      );

      try {
        await candidate.runWarmupSelfTest(validationImage);
        return candidate;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        console.warn(`[GLR] ${attempt.label} failed self-test:`, err);
        notes.push(`${attempt.label}: ${msg}`);
        await candidate.dispose();
      }
    }

    throw new Error(`GLR failed on all backends: [${envTag}] ${notes.join(' | ')}`);
  }

  private async runWarmupSelfTest(validationImage?: HTMLImageElement | null): Promise<void> {
    const modelSize = this.modelInputSize;
    let coords!: Float32Array;
    let vars!: Float32Array;

    if (this.wgslSession) {
      if (validationImage && validationImage.naturalWidth > 0 && validationImage.naturalHeight > 0) {
        const roi = buildInitialCenteredRoi(
          validationImage.naturalWidth,
          validationImage.naturalHeight,
          GLR_INPUT_SIZE
        );
        drawRoiToCanvas(
          validationImage,
          validationImage.naturalWidth,
          validationImage.naturalHeight,
          roi,
          this.scratchCanvas,
          this.scratchCtx,
          modelSize
        );
      } else {
        if (this.scratchCanvas.width !== modelSize || this.scratchCanvas.height !== modelSize) {
          this.scratchCanvas.width = modelSize;
          this.scratchCanvas.height = modelSize;
        }
        this.scratchCtx.fillStyle = '#000';
        this.scratchCtx.fillRect(0, 0, modelSize, modelSize);
      }
      const res = await this.wgslSession.runCanvasGpu(this.scratchCanvas);
      coords = res.coords;
      vars = res.vars;
    } else if (this.ortSession) {
      if (validationImage && validationImage.naturalWidth > 0 && validationImage.naturalHeight > 0) {
        const roi = buildInitialCenteredRoi(
          validationImage.naturalWidth,
          validationImage.naturalHeight,
          GLR_INPUT_SIZE
        );
        extractRoiNormalizedNhwc(
          validationImage,
          validationImage.naturalWidth,
          validationImage.naturalHeight,
          roi,
          this.scratchCanvas,
          this.scratchCtx,
          this.inputNchw,
          modelSize
        );
      } else {
        this.inputNchw.fill(0);
      }

      const passes = this.ortSession.graphCaptureEnabled ? 2 : 1;
      for (let p = 0; p < passes; p++) {
        const res = await this.ortSession.runNhwc(this.inputNchw);
        coords = res.coords;
        vars = res.vars;
      }
    } else {
      throw new Error('No GLR session initialized');
    }

    if (coords.length < GLR_NUM_LANDMARKS * 2 || vars.length < GLR_NUM_LANDMARKS) {
      throw new Error(`bad output len ${coords.length}/${vars.length}`);
    }

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    let validCount = 0;
    for (let i = 0; i < GLR_NUM_LANDMARKS; i++) {
      const x = coords[i * 2];
      const y = coords[i * 2 + 1];
      const v = vars[i];
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(v) || v < 0) {
        continue;
      }
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      this.sigmaScratch[validCount++] = Math.sqrt(v) / GLR_INPUT_SIZE;
    }

    if (validCount < GLR_NUM_LANDMARKS * 0.9) {
      throw new Error(`NaN (${validCount}/${GLR_NUM_LANDMARKS})`);
    }

    const spanX = maxX - minX;
    const spanY = maxY - minY;
    if (spanX < 40 || spanY < 40 || spanX > 600 || spanY > 600) {
      throw new Error(`span ${spanX.toFixed(0)}x${spanY.toFixed(0)}`);
    }

    const slice = this.sigmaScratch.subarray(0, validCount);
    slice.sort();
    const medianSigma = slice[validCount >>> 1];
    if (validationImage && medianSigma > 0.08) {
      throw new Error(`sigma ${medianSigma.toFixed(3)}`);
    }
  }

  resetTracking(): void {
    this.trackedRoi = null;
    this.consecutiveLowConf = 0;
  }

  async predictFrame(
    source: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement,
    srcWidth: number,
    srcHeight: number,
    options?: { forceBootstrap?: boolean }
  ): Promise<GlrPrediction> {
    const t0 = performance.now();

    const isStaticImage = Boolean(options?.forceBootstrap);
    let roi = isStaticImage ? null : this.trackedRoi;
    let isBootstrap = false;

    if (!roi) {
      isBootstrap = true;
      roi = await this.bootstrapRoi(source, srcWidth, srcHeight);
    }

    let pred = await this.runSinglePass(source, srcWidth, srcHeight, roi);

    if (isStaticImage && isBootstrap) {
      if (pred.medianNormalizedSigma >= BOOTSTRAP_REFINE_SIGMA_THRESHOLD) {
        const side = Math.min(srcWidth, srcHeight) * 0.62;
        const zoomedRoi: CropRoi = {
          source: {
            x: srcWidth * 0.5 - side * 0.5,
            y: srcHeight * 0.38 - side * 0.5,
            width: side,
            height: side,
          },
          destSize: GLR_INPUT_SIZE,
          scale: GLR_INPUT_SIZE / side,
        };
        const zoomedPred = await this.runSinglePass(source, srcWidth, srcHeight, zoomedRoi);
        if (zoomedPred.medianNormalizedSigma < pred.medianNormalizedSigma) {
          roi = zoomedRoi;
          pred = zoomedPred;
        }
      }

      if (pred.medianNormalizedSigma < BOOTSTRAP_REFINE_SIGMA_THRESHOLD) {
        const refined = buildRoiFromLandmarks(
          this.imageCoords,
          GLR_NUM_LANDMARKS,
          GLR_INPUT_SIZE,
          GLR_EXPANSION
        );
        if (refined) {
          roi = refined;
          pred = await this.runSinglePass(source, srcWidth, srcHeight, roi);
        }
      }
    }

    if (pred.valid || (isBootstrap && pred.medianNormalizedSigma < BOOTSTRAP_REFINE_SIGMA_THRESHOLD)) {
      const nextRoi = buildRoiFromLandmarks(
        this.imageCoords,
        GLR_NUM_LANDMARKS,
        GLR_INPUT_SIZE,
        GLR_EXPANSION
      );
      if (nextRoi) {
        if (this.trackedRoi && !isBootstrap) {
          const prev = this.trackedRoi.source;
          const next = nextRoi.source;
          const prevCx = prev.x + prev.width * 0.5;
          const prevCy = prev.y + prev.height * 0.5;
          const nextCx = next.x + next.width * 0.5;
          const nextCy = next.y + next.height * 0.5;
          const relDx = Math.abs(nextCx - prevCx) / Math.max(1, prev.width);
          const relDy = Math.abs(nextCy - prevCy) / Math.max(1, prev.height);
          const relDs = Math.abs(next.width - prev.width) / Math.max(1, prev.width);

          // Deadband hysteresis: ignore sub-pixel FP16 landmark noise when the head
          // is still so the crop stays 100% locked instead of oscillating in a loop.
          if (relDx >= 0.015 || relDy >= 0.015 || relDs >= 0.025) {
            const a = 0.28;
            const side = prev.width * (1 - a) + next.width * a;
            const cx = prevCx * (1 - a) + nextCx * a;
            const cy = prevCy * (1 - a) + nextCy * a;
            this.trackedRoi = {
              source: { x: cx - side * 0.5, y: cy - side * 0.5, width: side, height: side },
              destSize: GLR_INPUT_SIZE,
              scale: GLR_INPUT_SIZE / side,
            };
          }
        } else {
          this.trackedRoi = nextRoi;
        }
      }
      this.consecutiveLowConf = 0;
    } else {
      this.consecutiveLowConf++;
      if (this.consecutiveLowConf >= 5) {
        this.trackedRoi = null;
        this.consecutiveLowConf = 0;
      }
    }

    pred.inferenceMs = performance.now() - t0;
    return pred;
  }

  private async bootstrapRoi(
    source: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement,
    srcWidth: number,
    srcHeight: number
  ): Promise<CropRoi> {
    if (this.faceDetector) {
      try {
        const faces = await this.faceDetector.detect(source);
        if (faces.length > 0) {
          const b = faces[0].boundingBox;
          if (b.width > 16 && b.height > 16) {
            return buildSquareRoiFromBox(
              { x: b.x, y: b.y, width: b.width, height: b.height },
              GLR_INPUT_SIZE,
              0.35
            );
          }
        }
      } catch {
        // Fallback to centered portrait ROI
      }
    }
    return buildInitialCenteredRoi(srcWidth, srcHeight, GLR_INPUT_SIZE);
  }

  private async runSinglePass(
    source: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement,
    srcWidth: number,
    srcHeight: number,
    roi: CropRoi
  ): Promise<GlrPrediction> {
    const modelSize = this.modelInputSize;
    let rawResult: { coords: Float32Array; vars: Float32Array } | null = null;

    // Zero-WASM Pure WGSL path: zero-readback GPU texture copy -> 1 compute pass (130 ops) -> 8.7 KB readback
    if (this.wgslSession) {
      drawRoiToCanvas(
        source,
        srcWidth,
        srcHeight,
        roi,
        this.scratchCanvas,
        this.scratchCtx,
        modelSize
      );
      rawResult = await this.wgslSession.runCanvasGpu(this.scratchCanvas);
    } else if (this.ortSession) {
      if (this.accelerator === 'webgpu') {
        const rgba = extractRoiRgba(
          source,
          srcWidth,
          srcHeight,
          roi,
          this.scratchCanvas,
          this.scratchCtx,
          modelSize
        );
        rawResult = await this.ortSession.runRgbaGpu(rgba);
      }

      if (!rawResult) {
        extractRoiNormalizedNhwc(
          source,
          srcWidth,
          srcHeight,
          roi,
          this.scratchCanvas,
          this.scratchCtx,
          this.inputNchw,
          modelSize
        );
        rawResult = await this.ortSession.runNhwc(this.inputNchw);
      }
    } else {
      throw new Error('GLR session disposed');
    }

    const { coords: rawCoords, vars: rawVars } = rawResult;

    this.roiCoords.set(rawCoords.subarray(0, GLR_NUM_LANDMARKS * 2));
    mapRoiToImageCoords(this.roiCoords, roi, this.imageCoords);

    const invRoiScale = 1.0 / roi.scale;
    const invDestSize = 1.0 / GLR_INPUT_SIZE;
    let inFrameCount = 0;

    for (let i = 0; i < GLR_NUM_LANDMARKS; i++) {
      const v = rawVars[i];
      const sigmaRoi = Math.sqrt(v > 0 ? v : 0);
      const normSigma = sigmaRoi * invDestSize;
      this.normalizedSigmas[i] = normSigma;
      this.imageSigmas[i] = sigmaRoi * invRoiScale;

      const ix = this.imageCoords[i * 2];
      const iy = this.imageCoords[i * 2 + 1];
      if (
        Number.isFinite(ix) &&
        Number.isFinite(iy) &&
        ix >= -srcWidth * 0.15 &&
        ix <= srcWidth * 1.15 &&
        iy >= -srcHeight * 0.15 &&
        iy <= srcHeight * 1.15
      ) {
        this.sigmaScratch[inFrameCount++] = normSigma;
      }
    }

    let medianSigma = Infinity;
    if (inFrameCount >= 80) {
      const slice = this.sigmaScratch.subarray(0, inFrameCount);
      slice.sort();
      medianSigma = slice[inFrameCount >>> 1];
    }

    const valid = Number.isFinite(medianSigma) && medianSigma < LOST_TRACK_SIGMA_THRESHOLD;

    return {
      imageCoords: this.imageCoords,
      roiCoords: this.roiCoords,
      imageSigmas: this.imageSigmas,
      normalizedSigmas: this.normalizedSigmas,
      medianNormalizedSigma: medianSigma,
      roi,
      valid,
      inferenceMs: 0,
    };
  }

  async dispose(): Promise<void> {
    await this.wgslSession?.dispose();
    await this.ortSession?.dispose();
  }
}
