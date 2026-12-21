import { CompiledModel, Tensor } from '@litertjs/core';
import { ActiveAccelerator, compileTfliteModel } from './litertRuntime';
import {
  CropRoi,
  buildInitialCenteredRoi,
  buildRoiFromLandmarks,
  buildSquareRoiFromBox,
  extractRoiRgbUint8,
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
/** Normalized sigma threshold above which we consider face tracking lost. */
const LOST_TRACK_SIGMA_THRESHOLD = 0.085;

/**
 * Browser-side runner for Google's GLR v4 (`glr_head_small` / ViT Edge XXS)
 * producing 729 dense facial + tongue landmarks and per-point uncertainties.
 */
export class GlrPredictor {
  private readonly model: CompiledModel;
  readonly accelerator: ActiveAccelerator;
  readonly fullyAccelerated: boolean;

  private readonly inputKey: string;
  private readonly coordsKey: string;
  private readonly varKey: string;
  private readonly scratchCanvas: HTMLCanvasElement;
  private readonly scratchCtx: CanvasRenderingContext2D;
  private readonly rgbBuffer = new Uint8Array(GLR_INPUT_SIZE * GLR_INPUT_SIZE * 3);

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
    fullyAccelerated: boolean
  ) {
    this.model = model;
    this.accelerator = accelerator;
    this.fullyAccelerated = fullyAccelerated;

    const inputs = model.getInputDetails();
    const outputs = model.getOutputDetails();
    this.inputKey = inputs[0]?.name ?? 'image';

    const coordOut = outputs.find((o) => o.name.includes('pixel') || o.shape[o.shape.length - 1] === 2);
    const varOut = outputs.find((o) => o.name.includes('var') || o.shape[o.shape.length - 1] === 1);
    this.coordsKey = coordOut?.name ?? outputs[0]?.name ?? 'landmarks_pixel';
    this.varKey = varOut?.name ?? outputs[1]?.name ?? 'landmarks_variances';

    this.scratchCanvas = document.createElement('canvas');
    this.scratchCanvas.width = GLR_INPUT_SIZE;
    this.scratchCanvas.height = GLR_INPUT_SIZE;
    const ctx = this.scratchCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Failed to create 2D canvas context for GLR ROI crop');
    this.scratchCtx = ctx;

    // Optional hardware-accelerated FaceDetector API (available on Android Chrome)
    const win = window as unknown as { FaceDetector?: new (opts?: object) => NativeFaceDetector };
    if (typeof win.FaceDetector === 'function') {
      try {
        this.faceDetector = new win.FaceDetector({ fastMode: true, maxDetectedFaces: 1 });
      } catch {
        this.faceDetector = null;
      }
    }
  }

  static async create(modelBytes: Uint8Array, preferWebGpu = true): Promise<GlrPredictor> {
    const compiled = await compileTfliteModel(modelBytes, { preferWebGpu, fp16Gpu: true });
    return new GlrPredictor(compiled.model, compiled.accelerator, compiled.fullyAccelerated);
  }

  resetTracking(): void {
    this.trackedRoi = null;
    this.consecutiveLowConf = 0;
  }

  /**
   * Runs one tracked frame (or 2-step bootstrap refinement when acquiring a face).
   */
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

    // On bootstrap (first frame or static image), do one refinement pass centered on predicted landmarks
    if (isBootstrap && pred.valid) {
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

    if (pred.valid) {
      const nextRoi = buildRoiFromLandmarks(
        this.imageCoords,
        GLR_NUM_LANDMARKS,
        GLR_INPUT_SIZE,
        GLR_EXPANSION
      );
      if (nextRoi) {
        // Lightly smooth ROI center/size across frames to eliminate crop jitter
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
      this.rgbBuffer
    );

    const hostInput = new Tensor(this.rgbBuffer, [1, GLR_INPUT_SIZE, GLR_INPUT_SIZE, 3]);
    let modelInput: Tensor = hostInput;
    let outputs: Record<string, Tensor> | Tensor[] | null = null;

    try {
      if (this.accelerator === 'webgpu') {
        try {
          modelInput = await hostInput.moveTo('webgpu');
        } catch {
          modelInput = hostInput;
        }
      }

      outputs = await this.model.run({ [this.inputKey]: modelInput });

      const coordTensor = outputs[this.coordsKey];
      const varTensor = outputs[this.varKey];
      if (!coordTensor || !varTensor) {
        throw new Error(`Unexpected GLR outputs: ${Object.keys(outputs).join(', ')}`);
      }

      const coordHost =
        coordTensor.accelerator === 'wasm' ? coordTensor : await coordTensor.moveTo('wasm');
      const varHost =
        varTensor.accelerator === 'wasm' ? varTensor : await varTensor.moveTo('wasm');

      const rawCoords = coordHost.toTypedArray() as Float32Array;
      const rawVars = varHost.toTypedArray() as Float32Array;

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
          ix >= -srcWidth * 0.1 &&
          ix <= srcWidth * 1.1 &&
          iy >= -srcHeight * 0.1 &&
          iy <= srcHeight * 1.1
        ) {
          this.sigmaScratch[inFrameCount++] = normSigma;
        }
      }

      if (coordHost !== coordTensor) coordHost.delete();
      if (varHost !== varTensor) varHost.delete();

      let medianSigma = Infinity;
      if (inFrameCount >= 100) {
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
    } finally {
      if (outputs) {
        const list = Array.isArray(outputs) ? outputs : Object.values(outputs);
        for (const t of list) {
          if (!t.deleted) t.delete();
        }
      }
      if (!modelInput.deleted) modelInput.delete();
      if (modelInput !== hostInput && !hostInput.deleted) hostInput.delete();
    }
  }

  dispose(): void {
    if (!this.model.deleted) {
      this.model.delete();
    }
  }
}
