import { CompiledModel, Tensor } from '@litertjs/core';
import { ActiveAccelerator, compileTfliteModel, initLiteRtRuntime } from './litertRuntime';
import {
  CropRoi,
  buildInitialCenteredRoi,
  buildRoiFromLandmarks,
  buildSquareRoiFromBox,
  extractRoiRgbUint8,
  mapRoiToImageCoords,
} from './roi';
import { patchTfliteUint8InputToFloat32 } from './tflitePatch';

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
 * producing 729 dense facial + tongue landmarks and per-point uncertainties.
 */
export class GlrPredictor {
  private readonly model: CompiledModel;
  readonly accelerator: ActiveAccelerator;
  readonly fullyAccelerated: boolean;
  readonly backendLabel: string;
  readonly shortBadgeLabel: string;
  readonly fallbackReason: string | null;
  private readonly useFloat32Input: boolean;

  private readonly inputKey: string;
  private readonly coordsKey: string;
  private readonly varKey: string;
  private readonly scratchCanvas: HTMLCanvasElement;
  private readonly scratchCtx: CanvasRenderingContext2D;
  private readonly rgbUint8 = new Uint8Array(GLR_INPUT_SIZE * GLR_INPUT_SIZE * 3);
  private readonly rgbFloat32 = new Float32Array(GLR_INPUT_SIZE * GLR_INPUT_SIZE * 3);

  private readonly imageCoords = new Float32Array(GLR_NUM_LANDMARKS * 2);
  private readonly roiCoords = new Float32Array(GLR_NUM_LANDMARKS * 2);
  private readonly imageSigmas = new Float32Array(GLR_NUM_LANDMARKS);
  private readonly normalizedSigmas = new Float32Array(GLR_NUM_LANDMARKS);
  private readonly sigmaScratch = new Float32Array(GLR_NUM_LANDMARKS);

  private trackedRoi: CropRoi | null = null;
  private faceDetector: NativeFaceDetector | null = null;
  private consecutiveLowConf = 0;

  private constructor(
    model: CompiledModel,
    accelerator: ActiveAccelerator,
    fullyAccelerated: boolean,
    backendLabel: string,
    shortBadgeLabel: string,
    useFloat32Input: boolean,
    fallbackReason: string | null
  ) {
    this.model = model;
    this.accelerator = accelerator;
    this.fullyAccelerated = fullyAccelerated;
    this.backendLabel = backendLabel;
    this.shortBadgeLabel = shortBadgeLabel;
    this.useFloat32Input = useFloat32Input;
    this.fallbackReason = fallbackReason;

    const inputs = model.getInputDetails();
    const outputs = model.getOutputDetails();
    this.inputKey = inputs[0]?.name ?? 'image';

    const coordOut = outputs.find(
      (o) => o.name.includes('pixel') || o.shape[o.shape.length - 1] === 2
    );
    const varOut = outputs.find(
      (o) => o.name.includes('var') || o.shape[o.shape.length - 1] === 1
    );
    this.coordsKey = coordOut?.name ?? outputs[0]?.name ?? 'landmarks_pixel';
    this.varKey = varOut?.name ?? outputs[1]?.name ?? 'landmarks_variances';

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

  /**
   * Compiles GLR and runs a real-face accuracy self-test across candidate
   * accelerators, starting with a Float32-input patched graph for WebGPU
   * (avoiding mobile GPU uint8 storage buffer issues) before falling back to
   * multi-threaded XNNPACK WASM.
   */
  static async create(
    modelBytes: Uint8Array,
    preferWebGpu = true,
    validationImage?: HTMLImageElement | null
  ): Promise<GlrPredictor> {
    const caps = await initLiteRtRuntime();
    const float32Patched = patchTfliteUint8InputToFloat32(modelBytes);
    const wasmThreadsLabel = caps.threads
      ? `WASM ${Math.min(4, Math.max(2, caps.threadCount))}T`
      : 'WASM 1T';

    interface Attempt {
      bytes: Uint8Array;
      preferWebGpu: boolean;
      fp16Gpu: boolean;
      useF32Input: boolean;
      label: string;
      shortLabel: string;
    }

    const attempts: Attempt[] = [];
    if (preferWebGpu && caps.webgpu) {
      if (float32Patched) {
        attempts.push({
          bytes: float32Patched,
          preferWebGpu: true,
          fp16Gpu: false,
          useF32Input: true,
          label: 'WebGPU FP32 (F32)',
          shortLabel: 'WebGPU FP32',
        });
        attempts.push({
          bytes: float32Patched,
          preferWebGpu: true,
          fp16Gpu: true,
          useF32Input: true,
          label: 'WebGPU FP16 (F32)',
          shortLabel: 'WebGPU FP16',
        });
      }
      attempts.push({
        bytes: modelBytes,
        preferWebGpu: true,
        fp16Gpu: false,
        useF32Input: false,
        label: 'WebGPU FP32 (U8)',
        shortLabel: 'WebGPU FP32',
      });
    }

    attempts.push({
      bytes: modelBytes,
      preferWebGpu: false,
      fp16Gpu: false,
      useF32Input: false,
      label: `XNNPACK ${wasmThreadsLabel}`,
      shortLabel: wasmThreadsLabel,
    });

    const notes: string[] = [];
    const envTag = `coi=${caps.crossOriginIsolated ? 1 : 0} simd=${caps.relaxedSimd ? 1 : 0} thr=${caps.threads ? caps.threadCount : 1} gpu=${caps.webgpu ? 1 : 0}`;
    if (preferWebGpu && !caps.webgpu) {
      notes.push('WebGPU unavailable');
    }

    for (const attempt of attempts) {
      let compiled;
      try {
        compiled = await compileTfliteModel(attempt.bytes, {
          preferWebGpu: attempt.preferWebGpu,
          fp16Gpu: attempt.fp16Gpu,
          allowWasmFallback: !attempt.preferWebGpu,
        });
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        notes.push(`${attempt.label} compile: ${msg}`);
        continue;
      }

      const label =
        compiled.accelerator === 'wasm'
          ? `XNNPACK ${wasmThreadsLabel}`
          : compiled.fullyAccelerated
            ? attempt.label
            : `${attempt.label} + WASM`;

      const shortLabel =
        compiled.accelerator === 'wasm' ? wasmThreadsLabel : attempt.shortLabel;

      const diagSummary =
        notes.length > 0
          ? `[${envTag}] ${notes.join(' | ')}`
          : compiled.accelerator === 'wasm'
            ? `[${envTag}]`
            : null;

      const candidate = new GlrPredictor(
        compiled.model,
        compiled.accelerator,
        compiled.fullyAccelerated,
        label,
        shortLabel,
        attempt.useF32Input,
        diagSummary
      );

      try {
        await candidate.runWarmupSelfTest(validationImage);
        return candidate;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        console.warn(`[GLR] Backend ${label} failed self-test:`, err);
        notes.push(`${attempt.label}: ${msg}`);
        candidate.dispose();
      }
    }

    throw new Error(`GLR failed on all backends: ${notes.join(' | ')}`);
  }

  private async runWarmupSelfTest(validationImage?: HTMLImageElement | null): Promise<void> {
    if (validationImage && validationImage.naturalWidth > 0 && validationImage.naturalHeight > 0) {
      const roi = buildInitialCenteredRoi(
        validationImage.naturalWidth,
        validationImage.naturalHeight,
        GLR_INPUT_SIZE
      );
      extractRoiRgbUint8(
        validationImage,
        validationImage.naturalWidth,
        validationImage.naturalHeight,
        roi,
        this.scratchCanvas,
        this.scratchCtx,
        this.rgbUint8
      );
    } else {
      this.rgbUint8.fill(128);
    }

    const { coords, vars } = await this.executeRaw(this.rgbUint8);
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

    let roi = options?.forceBootstrap ? null : this.trackedRoi;
    let isBootstrap = false;

    if (!roi) {
      isBootstrap = true;
      roi = await this.bootstrapRoi(source, srcWidth, srcHeight);
    }

    let pred = await this.runSinglePass(source, srcWidth, srcHeight, roi);

    if (isBootstrap) {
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

    if (pred.valid) {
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
      if (this.consecutiveLowConf >= 3) {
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

  private async executeRaw(rgb: Uint8Array): Promise<{ coords: Float32Array; vars: Float32Array }> {
    let hostInput: Tensor;
    if (this.useFloat32Input) {
      const f32 = this.rgbFloat32;
      for (let i = 0; i < rgb.length; i++) f32[i] = rgb[i];
      hostInput = new Tensor(f32, [1, GLR_INPUT_SIZE, GLR_INPUT_SIZE, 3]);
    } else {
      hostInput = new Tensor(rgb, [1, GLR_INPUT_SIZE, GLR_INPUT_SIZE, 3]);
    }

    let outputs: Record<string, Tensor> | Tensor[] | null = null;
    try {
      outputs = await this.model.run({ [this.inputKey]: hostInput });

      let coordTensor: Tensor | undefined;
      let varTensor: Tensor | undefined;
      if (Array.isArray(outputs)) {
        coordTensor = outputs[0];
        varTensor = outputs[1];
      } else {
        coordTensor = outputs[this.coordsKey];
        varTensor = outputs[this.varKey];
      }
      if (!coordTensor || !varTensor) {
        throw new Error(
          `Unexpected GLR outputs: ${Array.isArray(outputs) ? outputs.length : Object.keys(outputs).join(', ')}`
        );
      }

      const rawCoords = (await coordTensor.data()) as Float32Array;
      const rawVars = (await varTensor.data()) as Float32Array;
      return { coords: rawCoords, vars: rawVars };
    } finally {
      if (outputs) {
        const list = Array.isArray(outputs) ? outputs : Object.values(outputs);
        for (const t of list) {
          if (!t.deleted) t.delete();
        }
      }
      if (!hostInput.deleted) hostInput.delete();
    }
  }

  private async runSinglePass(
    source: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement,
    srcWidth: number,
    srcHeight: number,
    roi: CropRoi
  ): Promise<GlrPrediction> {
    extractRoiRgbUint8(
      source,
      srcWidth,
      srcHeight,
      roi,
      this.scratchCanvas,
      this.scratchCtx,
      this.rgbUint8
    );

    const { coords: rawCoords, vars: rawVars } = await this.executeRaw(this.rgbUint8);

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
    if (!this.model.deleted) {
      this.model.delete();
    }
  }
}
