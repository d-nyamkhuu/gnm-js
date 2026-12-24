import { GnmLandmarkFitter } from '../gnm/gnmFitter';
import { GnmLandmarkModel, loadGnmLandmarkModel } from '../gnm/gnmLandmarkModel';
import { OPENXR_EXPRESSION_NAMES, OpenXRSignalPostprocessor } from '../gnm/openxrPostprocess';
import { GlrPredictor, type GlrPrediction } from '../inference/glrPredictor';
import type { MediaPipeTurboTracker } from '../inference/mediapipeTracker';
import {
  evictCachedBinary,
  fetchCachedBinary,
  resolveAssetUrls,
  type FetchProgress,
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
  /** Model bytes received so far, while `stage` is `'downloading'`. */
  loadedBytes?: number;
  /** Expected model bytes, while `stage` is `'downloading'`. */
  totalBytes?: number;
}

/** The engine that is currently running inference. */
export interface TrackerBackendInfo {
  /** Descriptive name, e.g. `'Pure WGSL FP16 (130 ops)'`. */
  label: string;
  /** Badge-sized name, e.g. `'WGSL FP16'`. */
  shortLabel: string;
  accelerator: 'webgpu' | 'webgl' | 'wasm';
  /** Diagnostics, including why a faster backend was not used. */
  note: string | null;
  /** True when frames reach the GPU without a CPU pixel loop. */
  zeroCopyVideo: boolean;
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
   * (e.g. `'https://d-nyamkhuu.github.io/gnm-tracker/'`).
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
  /** Optional portrait used to check a GNM backend's accuracy before it is accepted. */
  validationImage?: HTMLImageElement | null;
  /** Optional progress callback during initial download/compilation. */
  onProgress?: (progress: LoadProgress) => void;
  /** Called when tracking moved to another backend because the GPU failed. */
  onBackendChange?: (info: TrackerBackendInfo, reason: string) => void;
}

export interface PredictOptions {
  /**
   * Treat input as a single static photo (disables temporal smoothing and runs extra refine pass).
   * Photos are independent of each other and of any stream: only Zero Pose carries over.
   */
  staticImage?: boolean;
  /** Explicit source width override (inferred automatically for video/image/canvas/ImageBitmap). */
  width?: number;
  /** Explicit source height override (inferred automatically for video/image/canvas/ImageBitmap). */
  height?: number;
}

/** One result. Its arrays belong to the caller and are never reused by the tracker. */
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
  /** Per-landmark uncertainty relative to the face crop in `'gnm'` mode (empty in `'turbo'`). */
  landmarkSigmas: Float32Array;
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
  /** Abort to cancel while the permission prompt is open. The camera is then released. */
  signal?: AbortSignal;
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
  const stop = () => {
    for (const track of stream.getTracks()) track.stop();
    if (videoEl.srcObject === stream) {
      videoEl.pause();
      videoEl.srcObject = null;
    }
  };
  // The browser grants the camera even if the caller gave up during the prompt.
  try {
    options.signal?.throwIfAborted();
    videoEl.srcObject = stream;
    videoEl.playsInline = true;
    videoEl.muted = true;
    videoEl.autoplay = true;
    await videoEl.play();
    options.signal?.throwIfAborted();
  } catch (err) {
    stop();
    throw err;
  }
  return { stream, stop };
}

const LOST_FACE_FRAMES = 10;
const GPU_FAILURE_WINDOW_MS = 5 * 60_000;
/** Raised by drawing an unusable source, so a different backend would not help. */
const INPUT_ERROR_NAMES = new Set(['SecurityError', 'InvalidStateError']);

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
  private preferWebGpu: boolean;
  private readonly sharedGpuDevice: GPUDevice | null;
  private readonly mediapipeDelegate?: 'CPU' | 'GPU';
  private readonly validationImage: HTMLImageElement | null;
  private readonly onProgress?: (progress: LoadProgress) => void;
  private readonly onBackendChange?: (info: TrackerBackendInfo, reason: string) => void;

  private activeMode: TrackerMode;
  private expressionGain: number;
  private temporalSmoothness: number;
  private enablePostprocess: boolean;
  private calibrateIdentity: boolean;

  private gnmModel: GnmLandmarkModel | null = null;
  private glr: GlrPredictor | null = null;
  private mapper: OpenXRExpressionMapper | null = null;
  private fitter: GnmLandmarkFitter | null = null;
  private mpTracker: MediaPipeTurboTracker | null = null;
  private readonly postprocessor = new OpenXRSignalPostprocessor();

  private gnmInitPromise: Promise<void> | null = null;
  private mpInitPromise: Promise<MediaPipeTurboTracker> | null = null;
  private bitmapCanvas: HTMLCanvasElement | null = null;
  private bitmapCtx: CanvasRenderingContext2D | null = null;

  /** Frames and state changes run one at a time, because the engines keep state between frames. */
  private queue: Promise<unknown> = Promise.resolve();
  private readonly streams = new Set<StreamHandle>();
  private lastFrameWasStatic = false;
  private lostFrames = 0;
  private lastGpuFailureAt = -Infinity;
  private backendRequest = 0;
  private disposed = false;
  private disposePromise: Promise<void> | null = null;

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
    this.validationImage = opts.validationImage ?? null;
    this.onProgress = opts.onProgress;
    this.onBackendChange = opts.onBackendChange;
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
    await tracker.ensureEngine(resolvedMode);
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
    return this.backendInfo?.label ?? 'Uninitialized';
  }

  /** Details of the engine behind the current mode, or `null` while none is loaded. */
  get backendInfo(): TrackerBackendInfo | null {
    if (this.activeMode === 'turbo') {
      const mp = this.mpTracker;
      return (
        mp && {
          label: mp.backendLabel,
          shortLabel: mp.shortBadgeLabel,
          accelerator: mp.delegate === 'GPU' ? 'webgl' : 'wasm',
          note: null,
          zeroCopyVideo: false,
        }
      );
    }
    const glr = this.glr;
    return (
      glr && {
        label: glr.backendLabel,
        shortLabel: glr.shortBadgeLabel,
        accelerator: glr.accelerator,
        note: glr.fallbackReason,
        zeroCopyVideo: glr.zeroCopyVideoActive,
      }
    );
  }

  /** GNM landmark topology for drawing overlays, once `'gnm'` mode has loaded. */
  get landmarkModel(): GnmLandmarkModel | null {
    return this.gnmModel;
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
    await this.ensureEngine(mode);
    await this.enqueue(() => {
      this.activeMode = mode;
      this.resetTracking();
    });
  }

  /**
   * Moves `'gnm'` inference between WebGPU and CPU WASM. The current engine keeps running until
   * the new one is ready, and stays in use if the new one fails to load.
   */
  async setPreferWebGpu(preferWebGpu: boolean): Promise<void> {
    this.assertLive();
    const request = ++this.backendRequest;
    if (this.gnmInitPromise) await this.gnmInitPromise;
    if (request !== this.backendRequest) return;
    if (!this.glr) {
      // GNM is not loaded yet: this applies when it is.
      this.preferWebGpu = preferWebGpu;
      return;
    }
    const next = await this.createGlr(preferWebGpu, this.sharedGpuDevice);
    if (this.disposed || request !== this.backendRequest) {
      await next.dispose();
      return;
    }
    await this.enqueue(async () => {
      const old = this.glr;
      this.glr = next;
      this.preferWebGpu = preferWebGpu;
      await old?.dispose();
    });
  }

  /**
   * Anchors the current head & gaze pose as neutral zero pose, in the current mode.
   * It lasts until `clearNeutral()` or `reset()`, including across photos.
   */
  calibrateNeutral(): void {
    void this.enqueue(() => {
      if (this.activeMode === 'turbo') this.mpTracker?.calibrateNeutralPose();
      else this.fitter?.calibrateNeutralPose();
    }).catch(() => {});
  }

  /** Clears neutral pose calibration. */
  clearNeutral(): void {
    void this.enqueue(() => this.clearNeutralNow()).catch(() => {});
  }

  /** Resets all tracking state and Zero Pose (call when switching input sources). */
  reset(): void {
    void this.enqueue(() => {
      this.resetTracking();
      this.clearNeutralNow();
    }).catch(() => {});
  }

  private clearNeutralNow(): void {
    this.fitter?.clearNeutralCalibration();
    this.mpTracker?.clearNeutralCalibration();
  }

  /** Forgets everything learned from earlier frames except Zero Pose. */
  private resetTracking(): void {
    this.glr?.resetTracking();
    this.fitter?.reset({ keepNeutral: true });
    this.mpTracker?.resetTracking();
    this.postprocessor.reset();
    this.lostFrames = 0;
  }

  private assertLive(): void {
    if (this.disposed) throw new Error('GnmTracker has been disposed');
  }

  private enqueue<T>(task: () => T | Promise<T>): Promise<T> {
    const run = this.queue.then(() => {
      this.assertLive();
      return task();
    });
    this.queue = run.catch(() => {});
    return run;
  }

  /**
   * Runs one tracking pass on ANY visual source (`<video>`, `<img>`, `<canvas>`, or `ImageBitmap`).
   */
  async predict(input: TrackableInput, options: PredictOptions = {}): Promise<TrackingFrame> {
    this.assertLive();
    // Load outside the queue, so that disposing does not have to wait for a download.
    await this.ensureEngine(this.activeMode);
    return this.enqueue(() => this.predictNow(input, options));
  }

  private async predictNow(input: TrackableInput, options: PredictOptions): Promise<TrackingFrame> {
    const { source, width, height } = this.normalizeInput(input, options);
    const isStatic = Boolean(options.staticImage);
    const t0 = performance.now();

    if (width <= 0 || height <= 0) {
      return this.makeInvalidFrame(t0, width, height, 0);
    }
    if (isStatic || this.lastFrameWasStatic) this.resetTracking();
    this.lastFrameWasStatic = isStatic;

    if (this.activeMode === 'turbo') {
      const mp = this.mpTracker;
      if (!mp) throw new Error('Turbo engine is not loaded');
      await mp.setRunningMode(isStatic ? 'IMAGE' : 'VIDEO');
      const pred = mp.predictFrame(source, width, height, {
        expressionGain: this.expressionGain,
        smoothingAlpha: isStatic ? 0 : this.temporalSmoothness,
        staticRefine: isStatic,
      });
      if (!pred.valid) return this.makeInvalidFrame(t0, width, height, pred.inferenceMs);
      return {
        valid: true,
        mode: 'turbo',
        timestampMs: performance.now(),
        openxrWeights: pred.openxrWeights.slice(),
        headRotVec: pred.headRotVec.slice(),
        leftEyeRotVec: pred.leftEyeRotVec.slice(),
        rightEyeRotVec: pred.rightEyeRotVec.slice(),
        landmarks2d: pred.imageCoords.slice(),
        landmarkCount: pred.landmarkCount,
        landmarkSigmas: new Float32Array(0),
        sourceWidth: width,
        sourceHeight: height,
        medianSigma: 0,
        metrics: {
          inferenceMs: pred.inferenceMs,
          fitMs: 0,
          mapMs: 0,
          totalMs: performance.now() - t0,
        },
      };
    }

    const { fitter, mapper } = this;
    if (!fitter || !mapper) throw new Error('GNM engine is not loaded');
    const glrPred = await this.runGlr(source, width, height, isStatic);
    if (!glrPred.valid) {
      if (++this.lostFrames === LOST_FACE_FRAMES) fitter.notifyTrackingLost();
      return this.makeInvalidFrame(
        t0,
        width,
        height,
        glrPred.inferenceMs,
        glrPred.medianNormalizedSigma
      );
    }
    this.lostFrames = 0;

    const fit = fitter.fit(glrPred.imageCoords, glrPred.imageSigmas, width, height, {
      calibrateIdentity: this.calibrateIdentity,
      temporalSmoothness: isStatic ? 0 : this.temporalSmoothness,
      expressionGain: this.expressionGain,
      staticRefine: isStatic,
    });

    const mapped = await mapper.map(fit.pcaExpression383);
    const finalOpenXr = this.postprocessor.process(
      mapped.weights,
      fit.leftEyeRotVec,
      fit.rightEyeRotVec,
      {
        enabled: this.enablePostprocess && !isStatic,
        smoothingAlpha: isStatic ? 0 : this.temporalSmoothness,
      }
    );

    return {
      valid: true,
      mode: 'gnm',
      timestampMs: performance.now(),
      openxrWeights: finalOpenXr.slice(),
      headRotVec: fit.headRotVec.slice(),
      leftEyeRotVec: fit.leftEyeRotVec.slice(),
      rightEyeRotVec: fit.rightEyeRotVec.slice(),
      landmarks2d: glrPred.imageCoords.slice(),
      landmarkCount: 729,
      landmarkSigmas: glrPred.normalizedSigmas.slice(),
      sourceWidth: width,
      sourceHeight: height,
      medianSigma: glrPred.medianNormalizedSigma,
      metrics: {
        inferenceMs: glrPred.inferenceMs,
        fitMs: fit.fitMs,
        mapMs: mapped.mapMs,
        totalMs: performance.now() - t0,
      },
    };
  }

  private async runGlr(
    source: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement,
    width: number,
    height: number,
    isStatic: boolean
  ): Promise<GlrPrediction> {
    const glr = this.glr;
    if (!glr) throw new Error('GNM engine is not loaded');
    try {
      return await glr.predictFrame(source, width, height, { forceBootstrap: isStatic });
    } catch (err) {
      const isInputError = err instanceof DOMException && INPUT_ERROR_NAMES.has(err.name);
      if (this.disposed || isInputError || glr.accelerator !== 'webgpu') throw err;
      const recovered = await this.recoverFromGpuFailure(glr, err);
      return recovered.predictFrame(source, width, height, { forceBootstrap: isStatic });
    }
  }

  /**
   * Replaces an engine whose GPU device was lost or failed: first with a fresh device, and with
   * CPU WASM if that one fails again soon.
   */
  private async recoverFromGpuFailure(failed: GlrPredictor, err: unknown): Promise<GlrPredictor> {
    const reason = err instanceof Error ? err.message : String(err);
    const now = performance.now();
    const retryGpu = now - this.lastGpuFailureAt > GPU_FAILURE_WINDOW_MS;
    this.lastGpuFailureAt = now;
    console.warn(`[GnmTracker] GPU inference failed, ${retryGpu ? 'restarting' : 'using WASM'}:`, err);

    this.glr = null;
    this.gnmInitPromise = null;
    await failed.dispose().catch(() => {});
    // The shared device belongs to the caller and may be the one that was lost.
    const next = await this.createGlr(retryGpu, null);
    if (this.disposed) {
      await next.dispose();
      this.assertLive();
    }
    this.glr = next;
    if (this.backendInfo) this.onBackendChange?.(this.backendInfo, reason);
    return next;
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
    this.assertLive();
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

    const handle: StreamHandle = {
      get active() {
        return active;
      },
      stop: () => {
        active = false;
        this.streams.delete(handle);
        if (rafId) cancelAnimationFrame(rafId);
      },
    };
    this.streams.add(handle);
    return handle;
  }

  /** Stops all streams, waits for the frame in progress and releases the engines. */
  dispose(): Promise<void> {
    this.disposePromise ??= (async () => {
      this.disposed = true;
      for (const handle of [...this.streams]) handle.stop();
      await this.queue;
      // Engines that are still loading release themselves when they finish.
      const { glr, mpTracker } = this;
      this.glr = null;
      this.mpTracker = null;
      this.mapper = null;
      this.fitter = null;
      this.gnmModel = null;
      mpTracker?.dispose();
      await glr?.dispose();
    })();
    return this.disposePromise;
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
      openxrWeights: new Float32Array(68),
      headRotVec: new Float32Array(3),
      leftEyeRotVec: new Float32Array(3),
      rightEyeRotVec: new Float32Array(3),
      landmarks2d: new Float32Array(0),
      landmarkCount: 0,
      landmarkSigmas: new Float32Array(0),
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

  private async ensureEngine(mode: TrackerMode): Promise<void> {
    this.assertLive();
    if (mode === 'turbo') await this.ensureTurboEngine();
    else await this.ensureGnmEngine();
    this.assertLive();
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
      this.gnmModel ??= await loadGnmLandmarkModel(this.assets.dataDir);
      this.fitter ??= new GnmLandmarkFitter(this.gnmModel);

      const track = this.trackDownloads();
      const [mapper, glr] = await Promise.all([
        this.mapper ?? this.loadMapper(track(2_707_332)),
        this.createGlr(this.preferWebGpu, this.sharedGpuDevice, track(16_660_000)),
      ]);
      if (this.disposed) {
        await glr.dispose();
        this.assertLive();
      }
      this.mapper = mapper;
      this.glr = glr;
    })().catch((err) => {
      this.gnmInitPromise = null;
      throw err;
    });

    return this.gnmInitPromise;
  }

  /** Returns a factory for per-file callbacks that report combined download progress. */
  private trackDownloads(): (expectedBytes: number) => (p: FetchProgress) => void {
    const files: { loaded: number; total: number }[] = [];
    return (expectedBytes) => {
      const file = { loaded: 0, total: expectedBytes };
      files.push(file);
      return (p) => {
        file.loaded = p.loaded;
        file.total = Math.max(file.total, p.total);
        const loadedBytes = files.reduce((sum, f) => sum + f.loaded, 0);
        const totalBytes = files.reduce((sum, f) => sum + f.total, 0);
        this.onProgress?.({
          stage: 'downloading',
          percent: Math.min(82, 12 + Math.round((loadedBytes / totalBytes) * 70)),
          message: p.fromCache ? 'Restoring cached GNM v4 models…' : 'Downloading GNM v4 models…',
          loadedBytes,
          totalBytes,
        });
      };
    };
  }

  private async loadMapper(onProgress: (p: FetchProgress) => void): Promise<OpenXRExpressionMapper> {
    const url = this.assets.expressionMapper;
    const bytes = await fetchCachedBinary(url, onProgress);
    try {
      return await OpenXRExpressionMapper.create(bytes);
    } catch (err) {
      await evictCachedBinary(url);
      throw err;
    }
  }

  private async createGlr(
    preferWebGpu: boolean,
    sharedGpuDevice: GPUDevice | null,
    onProgress?: (p: FetchProgress) => void
  ): Promise<GlrPredictor> {
    const { glrWgslPlan, glrWgslWeights, glrOnnxFp16, ortWasmDir } = this.assets;
    const useWgsl = preferWebGpu && (await GnmTracker.probeWebGpuF16(sharedGpuDevice));

    let wgslPlan: WgslModelPlan | null = null;
    let wgslWeights: Uint8Array | null = null;
    if (useWgsl) {
      const [planBytes, weightBytes] = await Promise.all([
        fetchCachedBinary(glrWgslPlan),
        fetchCachedBinary(glrWgslWeights, onProgress),
      ]);
      try {
        wgslPlan = JSON.parse(new TextDecoder().decode(planBytes)) as WgslModelPlan;
      } catch (err) {
        await evictCachedBinary(glrWgslPlan);
        throw err;
      }
      wgslWeights = weightBytes;
    }
    this.assertLive();

    this.onProgress?.({
      stage: 'compiling',
      percent: 86,
      message: useWgsl
        ? 'Compiling Pure WGSL FP16 compute graph…'
        : 'Initializing ONNX Runtime Web…',
    });
    return GlrPredictor.create({
      preferWebGpu,
      validationImage: this.validationImage,
      wgslPlan,
      wgslWeights,
      sharedGpuDevice,
      wasmBaseUrl: ortWasmDir,
      loadOnnxBytes: () => fetchCachedBinary(glrOnnxFp16, useWgsl ? undefined : onProgress),
    });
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
      if (this.disposed) {
        tracker.dispose();
        this.assertLive();
      }
      this.mpTracker = tracker;
      return tracker;
    })().catch((err) => {
      this.mpInitPromise = null;
      throw err;
    });

    return this.mpInitPromise;
  }
}
