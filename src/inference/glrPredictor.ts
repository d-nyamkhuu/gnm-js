import { ActiveAccelerator, OrtGlrSession, initOrtRuntime } from './ortGlrRunner';
import {
  CropRoi,
  buildInitialCenteredRoi,
  buildRoiFromLandmarks,
  buildSquareRoiFromBox,
  extractRoiNormalizedNchw,
  mapRoiToImageCoords,
} from './roi';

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
 * Browser-side runner for Google's GLR v4 (`glr_head_small` / ViT Edge XXS)
 * converted to NCHW mixed-precision FP16 ONNX and executed via ONNX Runtime Web
 * (WebGPU FP16 + Graph Capture + Zero-Copy Video Crop -> WebGPU FP16 -> WASM SIMD).
 */
export class GlrPredictor {
  private readonly ortSession: OrtGlrSession;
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
    ortSession: OrtGlrSession,
    accelerator: ActiveAccelerator,
    backendLabel: string,
    shortBadgeLabel: string,
    fallbackReason: string | null
  ) {
    this.ortSession = ortSession;
    this.accelerator = accelerator;
    this.fullyAccelerated = accelerator === 'webgpu';
    this.backendLabel = backendLabel;
    this.shortBadgeLabel = shortBadgeLabel;
    this.fallbackReason = fallbackReason;

    this.scratchCanvas = document.createElement('canvas');
    this.scratchCanvas.width = GLR_INPUT_SIZE;
    this.scratchCanvas.height = GLR_INPUT_SIZE;
    const ctx = this.scratchCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Failed to create 2D canvas context for GLR ROI crop');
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
    return this.ortSession.zeroCopyVideoActive;
  }

  /**
   * Initializes ONNX Runtime Web for `glr_head_small_fp16.onnx`, verifying
   * WebGPU FP16 with Graph Capture (both capture + replay passes!) before
   * falling back to standard WebGPU FP16 or multi-threaded SIMD128 WASM.
   */
  static async create(
    onnxBytes: Uint8Array,
    preferWebGpu = true,
    validationImage?: HTMLImageElement | null
  ): Promise<GlrPredictor> {
    const caps = await initOrtRuntime(preferWebGpu);
    const wasmTag = `WASM ${caps.threadCount}T`;
    const envTag = `coi=${caps.crossOriginIsolated ? 1 : 0} thr=${caps.threadCount} gpu=${caps.webgpu ? 1 : 0} f16=${caps.shaderF16 ? 1 : 0}`;
    const notes: string[] = [];

    const attempts: Array<{
      provider: ActiveAccelerator;
      graphCapture: boolean;
      label: string;
      shortLabel: string;
    }> = [];

    if (preferWebGpu && caps.webgpu) {
      attempts.push({
        provider: 'webgpu',
        graphCapture: true,
        label: caps.shaderF16 ? 'ORT WebGPU FP16 (GC)' : 'ORT WebGPU (GC)',
        shortLabel: caps.shaderF16 ? 'WebGPU+GC' : 'WebGPU',
      });
      attempts.push({
        provider: 'webgpu',
        graphCapture: false,
        label: caps.shaderF16 ? 'ORT WebGPU FP16' : 'ORT WebGPU',
        shortLabel: caps.shaderF16 ? 'WebGPU FP16' : 'WebGPU',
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
        session = await OrtGlrSession.create(onnxBytes, attempt.provider, attempt.graphCapture);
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
        candidate.dispose();
      }
    }

    throw new Error(`GLR failed on all backends: [${envTag}] ${notes.join(' | ')}`);
  }

  private async runWarmupSelfTest(validationImage?: HTMLImageElement | null): Promise<void> {
    if (validationImage && validationImage.naturalWidth > 0 && validationImage.naturalHeight > 0) {
      const roi = buildInitialCenteredRoi(
        validationImage.naturalWidth,
        validationImage.naturalHeight,
        GLR_INPUT_SIZE
      );
      extractRoiNormalizedNchw(
        validationImage,
        validationImage.naturalWidth,
        validationImage.naturalHeight,
        roi,
        this.scratchCanvas,
        this.scratchCtx,
        this.inputNchw
      );
    } else {
      this.inputNchw.fill(0);
    }

    // When Graph Capture is enabled, run twice: pass 1 captures, pass 2 verifies replay!
    const passes = this.ortSession.graphCaptureEnabled ? 2 : 1;
    let coords!: Float32Array;
    let vars!: Float32Array;
    for (let p = 0; p < passes; p++) {
      const res = await this.ortSession.runNchw(this.inputNchw);
      coords = res.coords;
      vars = res.vars;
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

    // Multi-pass zoom/refine ONLY for static single images.
    // During live camera/video, always run strictly 1 pass per frame so FPS never dips 3x!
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
          const a = 0.45;
          const prev = this.trackedRoi.source;
          const next = nextRoi.source;
          const side = prev.width * (1 - a) + next.width * a;
          const cx = (prev.x + prev.width * 0.5) * (1 - a) + (next.x + next.width * 0.5) * a;
          const cy = (prev.y + prev.height * 0.5) * (1 - a) + (next.y + next.height * 0.5) * a;
          this.trackedRoi = {
            source: { x: cx - side * 0.5, y: cy - side * 0.5, width: side, height: side },
            destSize: GLR_INPUT_SIZE,
            scale: GLR_INPUT_SIZE / side,
          };
        } else {
          this.trackedRoi = nextRoi;
        }
      }
      this.consecutiveLowConf = 0;
    } else {
      this.consecutiveLowConf++;
      // Auto-guard: if zero-copy GPUCrop fails to detect a face for 4 frames, verify once with
      // Canvas CPU crop (which always honors mobile EXIF/camera orientation); if Canvas works,
      // permanently disable GPUCrop for this session.
      if (
        this.consecutiveLowConf === 4 &&
        this.ortSession.zeroCopyVideoActive &&
        source instanceof HTMLVideoElement
      ) {
        const testRoi = buildInitialCenteredRoi(srcWidth, srcHeight, GLR_INPUT_SIZE);
        extractRoiNormalizedNchw(
          source,
          srcWidth,
          srcHeight,
          testRoi,
          this.scratchCanvas,
          this.scratchCtx,
          this.inputNchw
        );
        const cpuCheck = await this.ortSession.runNchw(this.inputNchw);
        const invDest = 1 / GLR_INPUT_SIZE;
        let cnt = 0;
        for (let i = 0; i < GLR_NUM_LANDMARKS; i++) {
          const v = cpuCheck.vars[i];
          if (Number.isFinite(v) && v >= 0) {
            this.sigmaScratch[cnt++] = Math.sqrt(v) * invDest;
          }
        }
        if (cnt >= 80) {
          const sl = this.sigmaScratch.subarray(0, cnt);
          sl.sort();
          if (sl[cnt >>> 1] < LOST_TRACK_SIGMA_THRESHOLD) {
            console.warn('[GLR] GPUCrop orientation/color mismatch detected; switching to Canvas crop.');
            this.ortSession.disableZeroCopyVideo();
            this.trackedRoi = null;
            this.consecutiveLowConf = 0;
          }
        }
      }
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
    let rawResult: { coords: Float32Array; vars: Float32Array } | null = null;

    // Fast path: zero-copy WebGPU GPUExternalTexture ROI crop + normalize directly from <video>
    if (source instanceof HTMLVideoElement) {
      rawResult = await this.ortSession.runVideoZeroCopy(source, srcWidth, srcHeight, roi);
    }

    if (!rawResult) {
      extractRoiNormalizedNchw(
        source,
        srcWidth,
        srcHeight,
        roi,
        this.scratchCanvas,
        this.scratchCtx,
        this.inputNchw
      );
      rawResult = await this.ortSession.runNchw(this.inputNchw);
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

  dispose(): void {
    this.ortSession.dispose();
  }
}
