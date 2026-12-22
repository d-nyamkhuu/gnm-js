import { GnmLandmarkFitter } from '../gnm/gnmFitter';
import { GnmLandmarkModel, loadGnmLandmarkModel } from '../gnm/gnmLandmarkModel';
import { OPENXR_EXPRESSION_NAMES, OpenXRSignalPostprocessor } from '../gnm/openxrPostprocess';
import { GlrPredictor } from '../inference/glrPredictor';
import type { MediaPipeTurboTracker } from '../inference/mediapipeTracker';
import {
  fetchCachedBinary,
  resolveAssetUrls,
  type GnmAssetUrls,
} from '../inference/modelCache';
import { OpenXRExpressionMapper } from '../inference/openxrMapper';
import type { WgslModelPlan } from '../inference/wgsl/wgslGlrRunner';

export type TrackerMode = 'gnm' | 'turbo';
export type InitialTrackerMode = 'auto' | TrackerMode;

/** Any browser visual frame source accepted by `GnmTracker.predict()`. */
export type TrackableInput =
  | HTMLVideoElement
  | HTMLImageElement
  | HTMLCanvasElement
  | ImageBitmap;

export interface LoadProgress {
  stage: 'probing' | 'downloading' | 'compiling' | 'ready';
  percent: number;
  message: string;
}

export interface GnmTrackerOptions {
  /**
   * Tracking engine mode:
   * - `'auto'` (default): uses `'gnm'` (Pure WGSL FP16, 729 pts + tongue) when WebGPU `shader-f16`
   *   is available, and `'turbo'` (MediaPipe 478 pts, 30-60 FPS WASM SIMD) otherwise.
   * - `'gnm'`: Google GNM `glr_head_small` (68 OpenXR channels including 5 tongue channels).
   * - `'turbo'`: MediaPipe Face Landmarker (52->68 OpenXR, sustained 30-60 FPS everywhere).
   */
  mode?: InitialTrackerMode;
  /**
   * Base URL where `models/`, `data/`, `mediapipe/`, and `wasm/ort/` are hosted.
   * Defaults to `'./'`. Can be a relative path (e.g. `'/gnm-assets/'`) or full CDN URL
   * (e.g. `'https://d-nyamkhuu.github.io/gnm-js/'`).
   */
  assetsBaseUrl?: string;
  /** Fine-grained overrides for individual model/WASM URLs. */
  assetUrls?: Partial<GnmAssetUrls>;
  /** Prefer WebGPU over CPU WASM in `'gnm'` mode (default `true`). */
  preferWebGpu?: boolean;
  /** Optional existing `GPUDevice` to share with Pure WGSL inference (useful on iOS Safari). */
  sharedGpuDevice?: GPUDevice | null;
  /** MediaPipe execution delegate in `'turbo'` mode (default `'CPU'` WASM SIMD XNNPACK). */
  mediapipeDelegate?: 'CPU' | 'GPU';
  /** Expression intensity multiplier (default `1.0`). */
  expressionGain?: number;
  /** Temporal smoothing factor `[0..0.85]` (default `0.35`). */
  temporalSmoothness?: number;
  /** Enable OpenXR tongue/wink/eye-look postprocessing in `'gnm'` mode (default `true`). */
  enablePostprocess?: boolean;
  /** Enable online 48-dim face identity calibration in `'gnm'` mode (default `true`). */
  calibrateIdentity?: boolean;
  /** Optional progress callback during initial download/compilation. */
  onProgress?: (progress: LoadProgress) => void;
}

export interface PredictOptions {
  /** Treat input as a single static photo (disables temporal smoothing and runs extra refine pass). */
  staticImage?: boolean;
  /** Explicit source width override (inferred automatically for video/image/canvas/ImageBitmap). */
  width?: number;
  /** Explicit source height override (inferred automatically for video/image/canvas/ImageBitmap). */
  height?: number;
}

export interface TrackingFrame {
  /** True when a face was confidently tracked in this frame. */
  valid: boolean;
  /** Active engine that produced this frame. */
  mode: TrackerMode;
  /** Monotonic `performance.now()` timestamp in ms. */
  timestampMs: number;
  /** 68 canonical Khronos `XR_ANDROID_face_tracking` blendshape weights `[0..1]`. */
  openxrWeights: Float32Array;
  /** Head rotation axis-angle `[rx, ry, rz]` in radians (right-handed Y-up, +Z toward camera). */
  headRotVec: Float32Array;
  /** Left eyeball rotation axis-angle `[rx, ry, rz]` in radians. */
  leftEyeRotVec: Float32Array;
  /** Right eyeball rotation axis-angle `[rx, ry, rz]` in radians. */
  rightEyeRotVec: Float32Array;
  /** Full-image 2D pixel landmarks `[x0, y0, x1, y1, ...]` (729 in `'gnm'`, 478 in `'turbo'`). */
  landmarks2d: Float32Array;
  /** Number of landmarks in `landmarks2d` (`729` or `478`, `0` when invalid). */
  landmarkCount: number;
  /** Source frame dimensions in pixels. */
  sourceWidth: number;
  sourceHeight: number;
  /** Median normalized landmark uncertainty in `'gnm'` mode (`0` in `'turbo'`). */
  medianSigma: number;
  /** Timing breakdown in milliseconds. */
  metrics: {
    inferenceMs: number;
    fitMs: number;
    mapMs: number;
    totalMs: number;
  };
}

export interface StreamHandle {
  /** Stops the tracking loop cleanly. */
  stop(): void;
  /** True while the loop is running. */
  readonly active: boolean;
}

export interface CameraStreamOptions {
  facingMode?: 'user' | 'environment';
  width?: number;
  height?: number;
  frameRate?: number;
}

export interface CameraStreamHandle {
  stream: MediaStream;
  stop(): void;
}

/**
 * Converts a 68-element OpenXR `Float32Array` into a plain `{ [expressionName]: weight }` map.
 */
export function openxrWeightsToRecord(weights: Float32Array): Record<string, number> {
  const out: Record<string, number> = {};
  for (let i = 0; i < OPENXR_EXPRESSION_NAMES.length; i++) {
    out[OPENXR_EXPRESSION_NAMES[i]] = weights[i] ?? 0;
  }
  return out;
}

/**
 * Convenience helper to attach a device camera (`getUserMedia`) to an `HTMLVideoElement`.
 */
export async function openCameraStream(
  videoEl: HTMLVideoElement,
  options: CameraStreamOptions = {}
): Promise<CameraStreamHandle> {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error('Camera access requires HTTPS (navigator.mediaDevices.getUserMedia unavailable)');
  }
  const stream = await navigator.mediaDevices.getUserMedia({
    video: {
      facingMode: { ideal: options.facingMode ?? 'user' },
      width: { ideal: options.width ?? 640 },
      height: { ideal: options.height ?? 480 },
      frameRate: { ideal: options.frameRate ?? 60 },
    },
    audio: false,
  });
  videoEl.srcObject = stream;
  videoEl.playsInline = true;
  videoEl.muted = true;
  videoEl.autoplay = true;
  await videoEl.play();

  return {
    stream,
    stop() {
      for (const track of stream.getTracks()) track.stop();
      if (videoEl.srcObject === stream) {
        videoEl.pause();
        videoEl.srcObject = null;
      }
    },
  };
}

/**
 * Framework-agnostic, zero-DOM real-time facial & OpenXR head tracking engine.
 *
 * Accepts ANY visual source (`HTMLVideoElement`, `HTMLImageElement`, `HTMLCanvasElement`,
 * or `ImageBitmap`) and outputs canonical 68-channel Khronos OpenXR weights, 3D head
 * rotation, bilateral eye gaze, and dense 2D landmarks suitable for Three.js, Babylon.js,
 * PlayCanvas, React Three Fiber, or custom rendering/streaming pipelines.
 */
export class GnmTracker {
  private readonly assets: GnmAssetUrls;
  private readonly preferWebGpu: boolean;
  private readonly sharedGpuDevice: GPUDevice | null;
  private readonly mediapipeDelegate?: 'CPU' | 'GPU';
  private readonly onProgress?: (progress: LoadProgress) => void;

  private activeMode: TrackerMode;
  private expressionGain: number;
  private temporalSmoothness: number;
  private enablePostprocess: boolean;
  private calibrateIdentity: boolean;

  private landmarkModel: GnmLandmarkModel | null = null;
  private glr: GlrPredictor | null = null;
  private mapper: OpenXRExpressionMapper | null = null;
  private fitter: GnmLandmarkFitter | null = null;
  private mpTracker: MediaPipeTurboTracker | null = null;
  private readonly postprocessor = new OpenXRSignalPostprocessor();

  private gnmInitPromise: Promise<void> | null = null;
  private mpInitPromise: Promise<MediaPipeTurboTracker> | null = null;
  private bitmapCanvas: HTMLCanvasElement | null = null;
  private bitmapCtx: CanvasRenderingContext2D | null = null;

  private readonly emptyWeights = new Float32Array(68);
  private readonly emptyVec3 = new Float32Array(3);
  private readonly emptyLandmarks = new Float32Array(0);
  private disposed = false;

  private constructor(mode: TrackerMode, opts: GnmTrackerOptions) {
    this.activeMode = mode;
    this.assets = resolveAssetUrls(opts.assetsBaseUrl ?? './', opts.assetUrls);
    this.preferWebGpu = opts.preferWebGpu ?? true;
    this.sharedGpuDevice = opts.sharedGpuDevice ?? null;
    this.mediapipeDelegate = opts.mediapipeDelegate;
    this.expressionGain = opts.expressionGain ?? 1.0;
    this.temporalSmoothness = opts.temporalSmoothness ?? 0.35;
    this.enablePostprocess = opts.enablePostprocess ?? true;
    this.calibrateIdentity = opts.calibrateIdentity ?? true;
    this.onProgress = opts.onProgress;
  }

  /** Creates and initializes a ready-to-use `GnmTracker` instance. */
  static async create(options: GnmTrackerOptions = {}): Promise<GnmTracker> {
    options.onProgress?.({ stage: 'probing', percent: 5, message: 'Probing hardware capabilities…' });

    let resolvedMode: TrackerMode;
    if (options.mode === 'gnm' || options.mode === 'turbo') {
      resolvedMode = options.mode;
    } else {
      const hasF16 = await GnmTracker.probeWebGpuF16(options.sharedGpuDevice ?? null);
      resolvedMode = (options.preferWebGpu ?? true) && hasF16 ? 'gnm' : 'turbo';
    }

    const tracker = new GnmTracker(resolvedMode, options);
    if (resolvedMode === 'turbo') {
      await tracker.ensureTurboEngine();
    } else {
      await tracker.ensureGnmEngine();
    }
    options.onProgress?.({ stage: 'ready', percent: 100, message: `Ready (${tracker.backendLabel})` });
    return tracker;
  }

  private static async probeWebGpuF16(sharedDevice: GPUDevice | null): Promise<boolean> {
    if (sharedDevice?.features.has('shader-f16')) return true;
    try {
      const gpu =
        typeof navigator !== 'undefined'
          ? (navigator as Navigator & { gpu?: GPU }).gpu
          : undefined;
      if (!gpu) return false;
      const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
      return Boolean(adapter?.features.has('shader-f16'));
    } catch {
      return false;
    }
  }

  get mode(): TrackerMode {
    return this.activeMode;
  }

  get backendLabel(): string {
    if (this.activeMode === 'turbo' && this.mpTracker) {
      return this.mpTracker.backendLabel;
    }
    return this.glr?.backendLabel ?? 'Uninitialized';
  }

  /** Updates runtime tracking parameters without reloading models. */
  setOptions(
    opts: Partial<
      Pick<
        GnmTrackerOptions,
        'expressionGain' | 'temporalSmoothness' | 'enablePostprocess' | 'calibrateIdentity'
      >
    >
  ): void {
    if (typeof opts.expressionGain === 'number') this.expressionGain = opts.expressionGain;
    if (typeof opts.temporalSmoothness === 'number') {
      this.temporalSmoothness = opts.temporalSmoothness;
    }
    if (typeof opts.enablePostprocess === 'boolean') {
      this.enablePostprocess = opts.enablePostprocess;
    }
    if (typeof opts.calibrateIdentity === 'boolean') {
      this.calibrateIdentity = opts.calibrateIdentity;
    }
  }

  /** Hot-swaps between `'gnm'` (68+tongue) and `'turbo'` (MediaPipe 30-60 FPS). */
  async setMode(mode: TrackerMode): Promise<void> {
    if (this.disposed) throw new Error('GnmTracker has been disposed');
    if (mode === 'turbo') {
      await this.ensureTurboEngine();
    } else {
      await this.ensureGnmEngine();
    }
    this.activeMode = mode;
    this.reset();
  }

  /** Anchors the current head & gaze pose as neutral zero pose. */
  calibrateNeutral(): void {
    this.fitter?.calibrateNeutralPose();
    this.mpTracker?.calibrateNeutralPose();
  }

  /** Clears neutral pose calibration. */
  clearNeutral(): void {
    this.fitter?.clearNeutralCalibration();
    this.mpTracker?.clearNeutralCalibration();
  }

  /** Resets temporal tracking state (call when switching input sources). */
  reset(): void {
    this.glr?.resetTracking();
    this.fitter?.reset();
    this.mpTracker?.resetTracking();
    this.postprocessor.reset();
  }

  /**
   * Runs one tracking pass on ANY visual source (`<video>`, `<img>`, `<canvas>`, or `ImageBitmap`).
   */
  async predict(input: TrackableInput, options: PredictOptions = {}): Promise<TrackingFrame> {
    if (this.disposed) throw new Error('GnmTracker has been disposed');

    const { source, width, height } = this.normalizeInput(input, options);
    const isStatic = Boolean(options.staticImage);
    const t0 = performance.now();

    if (width <= 0 || height <= 0) {
      return this.makeInvalidFrame(t0, width, height, 0);
    }

    if (this.activeMode === 'turbo') {
      const mp = await this.ensureTurboEngine();
      const pred = mp.predictFrame(source, width, height, {
        expressionGain: this.expressionGain,
        smoothingAlpha: isStatic ? 0 : this.temporalSmoothness,
        staticRefine: isStatic,
      });
      const totalMs = performance.now() - t0;
      return {
        valid: pred.valid,
        mode: 'turbo',
        timestampMs: performance.now(),
        openxrWeights: pred.openxrWeights,
        headRotVec: pred.headRotVec,
        leftEyeRotVec: pred.leftEyeRotVec,
        rightEyeRotVec: pred.rightEyeRotVec,
        landmarks2d: pred.imageCoords,
        landmarkCount: pred.landmarkCount,
        sourceWidth: width,
        sourceHeight: height,
        medianSigma: 0,
        metrics: {
          inferenceMs: pred.inferenceMs,
          fitMs: 0,
          mapMs: 0,
          totalMs,
        },
      };
    }

    await this.ensureGnmEngine();
    if (!this.glr || !this.fitter || !this.mapper) {
      return this.makeInvalidFrame(t0, width, height, 0);
    }

    const glrPred = await this.glr.predictFrame(source, width, height, {
      forceBootstrap: isStatic,
    });
    if (!glrPred.valid) {
      return this.makeInvalidFrame(
        t0,
        width,
        height,
        glrPred.inferenceMs,
        glrPred.medianNormalizedSigma
      );
    }

    const fit = this.fitter.fit(glrPred.imageCoords, glrPred.imageSigmas, width, height, {
      calibrateIdentity: this.calibrateIdentity,
      temporalSmoothness: isStatic ? 0 : this.temporalSmoothness,
      expressionGain: this.expressionGain,
      staticRefine: isStatic,
    });

    const mapped = await this.mapper.map(fit.pcaExpression383);
    const finalOpenXr = this.postprocessor.process(
      mapped.weights,
      fit.leftEyeRotVec,
      fit.rightEyeRotVec,
      {
        enabled: this.enablePostprocess && !isStatic,
        smoothingAlpha: isStatic ? 0 : this.temporalSmoothness,
      }
    );

    const totalMs = performance.now() - t0;
    return {
      valid: true,
      mode: 'gnm',
      timestampMs: performance.now(),
      openxrWeights: finalOpenXr,
      headRotVec: fit.headRotVec,
      leftEyeRotVec: fit.leftEyeRotVec,
      rightEyeRotVec: fit.rightEyeRotVec,
      landmarks2d: glrPred.imageCoords,
      landmarkCount: 729,
      sourceWidth: width,
      sourceHeight: height,
      medianSigma: glrPred.medianNormalizedSigma,
      metrics: {
        inferenceMs: glrPred.inferenceMs,
        fitMs: fit.fitMs,
        mapMs: mapped.mapMs,
        totalMs,
      },
    };
  }

  /**
   * Starts a continuous frame-synchronized tracking loop on a video or canvas element.
   * Uses `requestVideoFrameCallback` on `<video>` when supported for minimal latency.
   */
  startStream(
    source: HTMLVideoElement | HTMLCanvasElement,
    onFrame: (frame: TrackingFrame) => void,
    options?: { onError?: (err: unknown) => void }
  ): StreamHandle {
    let active = true;
    let inFlight = false;
    let frameSeq = 0;
    let lastProcessedSeq = -1;
    let rafId = 0;

    const isVideo = source instanceof HTMLVideoElement;
    const vidWithRvfc = isVideo
      ? (source as HTMLVideoElement & {
          requestVideoFrameCallback?: (cb: () => void) => number;
        })
      : null;
    const hasRvfc = Boolean(vidWithRvfc && typeof vidWithRvfc.requestVideoFrameCallback === 'function');

    const runStep = async () => {
      if (!active || inFlight || this.disposed) return;
      if (typeof document !== 'undefined' && document.hidden) {
        rafId = requestAnimationFrame(() => void runStep());
        return;
      }
      if (isVideo && (source.readyState < 2 || source.videoWidth <= 0)) {
        if (!hasRvfc) rafId = requestAnimationFrame(() => void runStep());
        return;
      }
      if (hasRvfc && frameSeq === lastProcessedSeq) return;

      inFlight = true;
      lastProcessedSeq = frameSeq;
      try {
        const frame = await this.predict(source);
        if (active) onFrame(frame);
      } catch (err) {
        if (active) options?.onError?.(err);
      } finally {
        inFlight = false;
        if (active) {
          if (hasRvfc) {
            if (frameSeq !== lastProcessedSeq) {
              setTimeout(() => void runStep(), 0);
            }
          } else {
            rafId = requestAnimationFrame(() => void runStep());
          }
        }
      }
    };

    if (hasRvfc && vidWithRvfc) {
      const onVideoFrame = () => {
        if (!active) return;
        frameSeq++;
        vidWithRvfc.requestVideoFrameCallback!(onVideoFrame);
        void runStep();
      };
      vidWithRvfc.requestVideoFrameCallback!(onVideoFrame);
    } else {
      rafId = requestAnimationFrame(() => void runStep());
    }

    return {
      get active() {
        return active;
      },
      stop() {
        active = false;
        if (rafId) cancelAnimationFrame(rafId);
      },
    };
  }

  async dispose(): Promise<void> {
    if (this.disposed) return;
    this.disposed = true;
    await this.glr?.dispose();
    this.glr = null;
    this.mpTracker?.dispose();
    this.mpTracker = null;
    this.mapper = null;
    this.fitter = null;
    this.landmarkModel = null;
  }

  private normalizeInput(
    input: TrackableInput,
    options: PredictOptions
  ): {
    source: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement;
    width: number;
    height: number;
  } {
    if (input instanceof HTMLVideoElement) {
      return {
        source: input,
        width: options.width ?? input.videoWidth,
        height: options.height ?? input.videoHeight,
      };
    }
    if (input instanceof HTMLImageElement) {
      return {
        source: input,
        width: options.width ?? input.naturalWidth,
        height: options.height ?? input.naturalHeight,
      };
    }
    if (input instanceof HTMLCanvasElement) {
      return {
        source: input,
        width: options.width ?? input.width,
        height: options.height ?? input.height,
      };
    }
    // ImageBitmap: draw onto reusable scratch canvas so both WGSL and MediaPipe accept it cleanly
    const w = options.width ?? input.width;
    const h = options.height ?? input.height;
    if (!this.bitmapCanvas) {
      this.bitmapCanvas = document.createElement('canvas');
      this.bitmapCtx = this.bitmapCanvas.getContext('2d', { alpha: false });
    }
    if (this.bitmapCanvas.width !== w || this.bitmapCanvas.height !== h) {
      this.bitmapCanvas.width = w;
      this.bitmapCanvas.height = h;
    }
    this.bitmapCtx?.drawImage(input, 0, 0, w, h);
    return { source: this.bitmapCanvas, width: w, height: h };
  }

  private makeInvalidFrame(
    t0: number,
    width: number,
    height: number,
    inferenceMs: number,
    medianSigma = Infinity
  ): TrackingFrame {
    return {
      valid: false,
      mode: this.activeMode,
      timestampMs: performance.now(),
      openxrWeights: this.emptyWeights,
      headRotVec: this.emptyVec3,
      leftEyeRotVec: this.emptyVec3,
      rightEyeRotVec: this.emptyVec3,
      landmarks2d: this.emptyLandmarks,
      landmarkCount: 0,
      sourceWidth: width,
      sourceHeight: height,
      medianSigma,
      metrics: {
        inferenceMs,
        fitMs: 0,
        mapMs: 0,
        totalMs: performance.now() - t0,
      },
    };
  }

  private ensureGnmEngine(): Promise<void> {
    if (this.glr && this.mapper && this.fitter) return Promise.resolve();
    if (this.gnmInitPromise) return this.gnmInitPromise;

    this.gnmInitPromise = (async () => {
      this.onProgress?.({
        stage: 'downloading',
        percent: 12,
        message: 'Loading GNM 729-vertex landmark basis…',
      });
      if (!this.landmarkModel) {
        this.landmarkModel = await loadGnmLandmarkModel(this.assets.dataDir);
        this.fitter = new GnmLandmarkFitter(this.landmarkModel);
      }

      const supportsWgslF16 =
        this.preferWebGpu && (await GnmTracker.probeWebGpuF16(this.sharedGpuDevice));

      let wgslPlan: WgslModelPlan | null = null;
      let wgslWeights: Uint8Array | null = null;
      let preloadedOnnx: Uint8Array | null = null;

      this.onProgress?.({
        stage: 'downloading',
        percent: 35,
        message: 'Fetching GNM v4 models…',
      });

      const mapperPromise = fetchCachedBinary(this.assets.expressionMapper);
      if (supportsWgslF16) {
        const [mapperBytes, planBytes, weightBytes] = await Promise.all([
          mapperPromise,
          fetchCachedBinary(this.assets.glrWgslPlan),
          fetchCachedBinary(this.assets.glrWgslWeights),
        ]);
        wgslPlan = JSON.parse(new TextDecoder().decode(planBytes)) as WgslModelPlan;
        wgslWeights = weightBytes;
        this.mapper = await OpenXRExpressionMapper.create(mapperBytes);
      } else {
        const [mapperBytes, onnxBytes] = await Promise.all([
          mapperPromise,
          fetchCachedBinary(this.assets.glrOnnxFp16),
        ]);
        preloadedOnnx = onnxBytes;
        this.mapper = await OpenXRExpressionMapper.create(mapperBytes);
      }

      this.onProgress?.({
        stage: 'compiling',
        percent: 82,
        message: supportsWgslF16
          ? 'Compiling Pure WGSL FP16 compute graph…'
          : 'Initializing ONNX Runtime Web…',
      });

      this.glr = await GlrPredictor.create({
        preferWebGpu: this.preferWebGpu,
        wgslPlan,
        wgslWeights,
        sharedGpuDevice: this.sharedGpuDevice,
        wasmBaseUrl: this.assets.ortWasmDir,
        loadOnnxBytes: async () => preloadedOnnx ?? fetchCachedBinary(this.assets.glrOnnxFp16),
      });
    })().catch((err) => {
      this.gnmInitPromise = null;
      throw err;
    });

    return this.gnmInitPromise;
  }

  private ensureTurboEngine(): Promise<MediaPipeTurboTracker> {
    if (this.mpTracker) return Promise.resolve(this.mpTracker);
    if (this.mpInitPromise) return this.mpInitPromise;

    this.mpInitPromise = (async () => {
      this.onProgress?.({
        stage: 'downloading',
        percent: 45,
        message: 'Loading MediaPipe Turbo Face Landmarker…',
      });
      const { MediaPipeTurboTracker } = await import('../inference/mediapipeTracker');
      const tracker = await MediaPipeTurboTracker.create({
        delegate: this.mediapipeDelegate,
        wasmPath: this.assets.mediapipeWasmDir,
        modelAssetPath: this.assets.mediapipeModel,
      });
      this.mpTracker = tracker;
      return tracker;
    })().catch((err) => {
      this.mpInitPromise = null;
      throw err;
    });

    return this.mpInitPromise;
  }
}
