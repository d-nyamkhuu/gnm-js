import './styles/main.css';
import { OpenXRAvatarScene } from './avatar/openxrAvatarScene';
import { ThermalGovernor } from './inference/thermalGovernor';
import {
  GnmTracker,
  openCameraStream,
  type CameraStreamHandle,
  type InitialTrackerMode,
  type LoadProgress,
  type TrackerMode,
  type TrackingFrame,
} from './lib/gnmTracker';
import { mirrorOpenXrWeights } from './lib/openxrAvatarDriver';
import { LandmarkOverlayRenderer } from './ui/landmarkOverlay';
import { OpenXRRigControls } from './ui/rigControls';
import type { FrameMetricSample } from './dev/remoteAgent';

type InputMode = 'none' | 'camera' | 'video' | 'image';

class GnmWebApp {
  private readonly avatarScene: OpenXRAvatarScene;
  private readonly rigControls: OpenXRRigControls;
  private readonly isMobile = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent);
  private readonly thermalGovernor = new ThermalGovernor(this.isMobile, false);

  private trackerMode: TrackerMode =
    new URLSearchParams(window.location.search).get('mode') === 'turbo' ? 'turbo' : 'gnm';
  private tracker: GnmTracker | null = null;
  private trackerPromise: Promise<GnmTracker> | null = null;
  private overlay: LandmarkOverlayRenderer | null = null;

  private inputMode: InputMode = 'none';
  private facingMode: 'user' | 'environment' = 'user';
  private camera: CameraStreamHandle | null = null;
  /** Aborted when the input is stopped or replaced, including while it is still opening. */
  private inputAbort: AbortController | null = null;
  private cameraOpening = false;
  private inputBlobUrl: string | null = null;
  private inferenceActive = false;
  private inferenceLoopToken = 0;
  private pendingImageFrame = false;
  private nextAllowedInferAt = 0;

  // Settings
  private mirror = true;
  private showLandmarks = true;
  private enablePostprocess = true;
  private calibrateIdentity = true;
  private manualMode = false;
  private temporalSmoothness = 0.35;
  private expressionGain = 1.0;

  // FPS tracking
  private frameTimes: number[] = [];
  private lastUiSync = 0;
  private frameMetricsListener: ((sample: FrameMetricSample) => void) | null = null;

  // DOM elements
  private readonly videoEl = document.getElementById('source-video') as HTMLVideoElement;
  private readonly imageEl = document.getElementById('source-image') as HTMLImageElement;
  private readonly overlayCanvas = document.getElementById('landmark-overlay') as HTMLCanvasElement;
  private readonly pipContainer = document.getElementById('pip-container')!;
  private readonly pipStatus = document.getElementById('pip-status')!;
  private readonly runtimeBadge = document.getElementById('runtime-badge')!;
  private readonly fpsReadout = document.getElementById('fps-readout')!;
  private readonly latencyReadout = document.getElementById('latency-readout')!;
  private readonly loaderBanner = document.getElementById('loader-banner')!;
  private readonly loaderTitle = document.getElementById('loader-title')!;
  private readonly loaderPercent = document.getElementById('loader-percent')!;
  private readonly loaderBar = document.getElementById('loader-bar')!;
  private readonly loaderDetail = document.getElementById('loader-detail')!;
  private readonly btnCamera = document.getElementById('btn-camera') as HTMLButtonElement;
  private readonly btnCameraLabel = document.getElementById('btn-camera-label')!;
  private readonly btnModeGnm = document.getElementById('btn-mode-gnm') as HTMLButtonElement | null;
  private readonly btnModeTurbo = document.getElementById(
    'btn-mode-turbo'
  ) as HTMLButtonElement | null;
  private readonly drawer = document.getElementById('controls-drawer')!;
  private readonly chkMirror = document.getElementById('chk-mirror') as HTMLInputElement;
  private readonly chkManual = document.getElementById('chk-manual-mode') as HTMLInputElement;
  private readonly chkThermalPacing = document.getElementById(
    'chk-thermal-pacing'
  ) as HTMLInputElement | null;

  private readonly diagMode = document.getElementById('diag-mode');
  private readonly diagGlr = document.getElementById('diag-glr')!;
  private readonly diagMapper = document.getElementById('diag-mapper')!;
  private readonly diagGlrMs = document.getElementById('diag-glr-ms')!;
  private readonly diagFitMs = document.getElementById('diag-fit-ms')!;
  private readonly diagMapMs = document.getElementById('diag-map-ms')!;
  private readonly diagSigma = document.getElementById('diag-sigma')!;
  private readonly diagStatus = document.getElementById('diag-status')!;
  private readonly diagWebGpuNote = document.getElementById('diag-webgpu-note')!;
  private readonly chkForceWasm = document.getElementById('chk-force-wasm') as HTMLInputElement;
  private switchingMode = false;

  constructor() {
    const avatarCanvas = document.getElementById('avatar-canvas') as HTMLCanvasElement;
    this.avatarScene = new OpenXRAvatarScene(avatarCanvas);
    this.avatarScene.setRenderSmoothing(this.temporalSmoothness);

    this.rigControls = new OpenXRRigControls((rigState) => {
      if (!this.manualMode) {
        this.manualMode = true;
        this.chkManual.checked = true;
      }
      this.avatarScene.setPose(
        {
          openxrWeights: rigState.weights,
          headRotVec: rigState.headRotVec,
          leftEyeRotVec: rigState.leftEyeRotVec,
          rightEyeRotVec: rigState.rightEyeRotVec,
          mirror: false,
        },
        true
      );
    });

    this.bindUiEvents();
    this.updateMirrorClasses();
    void this.bootstrap();
  }

  private async bootstrap(): Promise<void> {
    // Load default official OpenXR avatar immediately so 3D viewport is interactive right away
    this.avatarScene.loadAvatar('./avatars/avatar1.glb').catch((err) => {
      console.error('Failed to load initial avatar:', err);
    });

    this.syncModeButtons();

    try {
      this.setLoader(3, 'Initializing 3D OpenXR Viewport…', 'Hardware-accelerated 3D avatar stage');
      await this.avatarScene.init();
      this.overlay = new LandmarkOverlayRenderer(this.overlayCanvas);

      // Without a ?mode= override the SDK picks GNM HQ on WebGPU shader-f16 GPUs and Turbo 60
      // elsewhere (Firefox, older laptops/Android, CPU-only).
      const param = new URLSearchParams(window.location.search).get('mode');
      const mode: InitialTrackerMode =
        param === 'turbo' ? 'turbo' : param || this.chkForceWasm.checked ? 'gnm' : 'auto';
      const tracker = await this.openTracker(mode);
      this.trackerMode = tracker.mode;
      this.onEngineReady(tracker);
      this.updateBackendUi();

      this.setLoader(100, 'Ready — 100% on-device', 'Tap Start Camera or Demo Clip to begin');
      setTimeout(() => {
        this.loaderBanner.classList.add('done');
      }, 650);

      // Expose debug hook for automated browser verification
      (window as unknown as Record<string, unknown>).__gnmApp = this;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.error('[GNM Tracker] Initialization failed:', err);
      this.runtimeBadge.textContent = 'Load Error';
      this.diagStatus.textContent = msg;
      this.setLoader(0, 'Model initialization failed', msg);
    }
  }

  /** Creates the tracker once. A failed attempt can be repeated, e.g. in the other mode. */
  private openTracker(mode: InitialTrackerMode): Promise<GnmTracker> {
    this.trackerPromise ??= (async () => {
      const tracker = await GnmTracker.create({
        mode,
        preferWebGpu: !this.chkForceWasm.checked,
        sharedGpuDevice: this.avatarScene.gpuDevice,
        validationImage: await this.loadValidationImage(),
        onProgress: (progress) => this.showProgress(progress),
        onBackendChange: (_info, reason) => {
          this.updateBackendUi();
          this.diagStatus.textContent = `GPU error, engine restarted: ${reason}`.slice(0, 64);
        },
      });
      this.tracker = tracker;
      this.syncTrackerOptions();
      return tracker;
    })().catch((err) => {
      this.trackerPromise = null;
      throw err;
    });
    return this.trackerPromise;
  }

  private onEngineReady(tracker: GnmTracker): void {
    if (tracker.landmarkModel) this.overlay?.setGnmModel(tracker.landmarkModel);
    this.avatarScene.setTargetRenderFps(this.trackerMode === 'turbo' || !this.isMobile ? 60 : 30);
    this.updateBackendUi();
  }

  private syncTrackerOptions(): void {
    this.tracker?.setOptions({
      expressionGain: this.expressionGain,
      temporalSmoothness: this.temporalSmoothness,
      enablePostprocess: this.enablePostprocess,
      calibrateIdentity: this.calibrateIdentity,
    });
  }

  private showProgress(progress: LoadProgress): void {
    const { loadedBytes, totalBytes } = progress;
    const detail =
      loadedBytes !== undefined && totalBytes !== undefined
        ? `${(loadedBytes / 1e6).toFixed(1)} / ${(totalBytes / 1e6).toFixed(1)} MB · 100% client-side (cached after first load)`
        : '100% client-side · zero backend';
    this.setLoader(progress.percent, progress.message, detail);
  }

  private syncModeButtons(): void {
    this.btnModeGnm?.classList.toggle('active', this.trackerMode === 'gnm');
    this.btnModeTurbo?.classList.toggle('active', this.trackerMode === 'turbo');
    if (this.diagMode) {
      this.diagMode.textContent =
        this.trackerMode === 'turbo' ? 'Turbo 60 (MediaPipe)' : 'GNM HQ (68+Tongue)';
    }
  }

  async setTrackerMode(mode: TrackerMode): Promise<void> {
    if (this.switchingMode) return;
    if (this.trackerMode === mode && this.isReady()) return;

    this.switchingMode = true;
    this.runtimeBadge.textContent = mode === 'turbo' ? 'Loading Turbo…' : 'Loading GNM HQ…';
    this.diagStatus.textContent =
      mode === 'turbo' ? 'Loading MediaPipe Turbo…' : 'Loading GNM HQ engine…';
    try {
      const tracker = await this.openTracker(mode);
      await tracker.setMode(mode);
      this.trackerMode = mode;
      this.resetPacing();
      this.onEngineReady(tracker);

      if (this.inputMode === 'image') {
        this.pendingImageFrame = true;
        this.startInferenceLoop();
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.error(`[GNM Tracker] Failed to switch to ${mode}:`, err);
      this.diagStatus.textContent = msg.slice(0, 64);
      this.syncModeButtons();
      this.updateBackendUi();
    } finally {
      this.switchingMode = false;
    }
  }

  private loadValidationImage(): Promise<HTMLImageElement | null> {
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => resolve(null);
      img.src = './samples/image_01.jpg';
    });
  }

  private updateBackendUi(): void {
    this.syncModeButtons();
    const info = this.tracker?.backendInfo;
    if (!info) return;
    this.diagGlr.textContent = info.label;
    this.diagStatus.textContent = 'Ready';
    if (this.trackerMode === 'turbo') {
      this.runtimeBadge.textContent = info.shortLabel;
      this.diagMapper.textContent = 'ARKit→OpenXR (52→68)';
      this.diagWebGpuNote.textContent = `Avatar ${this.avatarScene.rendererBackend} 60Hz`;
      return;
    }
    this.diagMapper.textContent = 'JS MLP';
    this.runtimeBadge.textContent = info.shortLabel.startsWith('WGSL')
      ? info.shortLabel
      : `ORT · ${info.shortLabel}`;
    this.chkForceWasm.checked = info.accelerator === 'wasm';
    const note = info.note ?? (info.accelerator === 'webgpu' ? 'Native GPU OK' : 'Manual WASM');
    this.diagWebGpuNote.textContent = `${note} · ${this.avatarScene.rendererBackend}`;
  }

  /** Tracking continues on the current engine until the new one is ready. */
  private async switchBackend(preferWebGpu: boolean): Promise<void> {
    this.chkForceWasm.disabled = true;
    this.runtimeBadge.textContent = 'Switching…';
    try {
      const tracker = await (this.trackerPromise ?? this.openTracker('gnm'));
      await tracker.setPreferWebGpu(preferWebGpu);
      this.updateBackendUi();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.error('[GNM Tracker] Backend switch failed:', err);
      this.updateBackendUi();
      this.diagStatus.textContent = msg.slice(0, 64);
    } finally {
      this.chkForceWasm.disabled = false;
    }
  }

  private setLoader(percent: number, title: string, detail: string): void {
    this.loaderTitle.textContent = title;
    this.loaderPercent.textContent = `${percent}%`;
    this.loaderBar.style.width = `${percent}%`;
    this.loaderDetail.textContent = detail;
  }

  private bindUiEvents(): void {
    const appShell = document.getElementById('app')!;

    // Avatar chips
    document.querySelectorAll<HTMLButtonElement>('.avatar-chip[data-avatar]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const file = btn.dataset.avatar!;
        document.querySelectorAll('.avatar-chip').forEach((c) => c.classList.remove('active'));
        btn.classList.add('active');
        if (!(await this.showAvatar(`./avatars/${file}`, file))) btn.classList.remove('active');
      });
    });

    // Custom GLB upload
    const customGlbInput = document.getElementById('input-custom-glb') as HTMLInputElement;
    customGlbInput.addEventListener('change', async () => {
      const file = customGlbInput.files?.[0];
      if (!file) return;
      const blobUrl = URL.createObjectURL(file);
      document.querySelectorAll('.avatar-chip').forEach((c) => c.classList.remove('active'));
      await this.showAvatar(blobUrl, file.name);
      URL.revokeObjectURL(blobUrl);
      customGlbInput.value = '';
    });

    // Camera Start / Stop
    this.btnCamera.addEventListener('click', () => {
      if (this.inputMode === 'camera' || this.cameraOpening) {
        this.stopCurrentInput();
      } else {
        void this.startCamera();
      }
    });

    // Flip Front/Rear Camera
    document.getElementById('btn-flip-camera')?.addEventListener('click', () => {
      this.facingMode = this.facingMode === 'user' ? 'environment' : 'user';
      this.mirror = this.facingMode === 'user';
      this.chkMirror.checked = this.mirror;
      this.updateMirrorClasses();
      if (this.inputMode === 'camera' || this.cameraOpening) {
        void this.startCamera();
      }
    });

    // Bundled Demo Clip button
    document.getElementById('btn-sample-video')?.addEventListener('click', () => {
      void this.startVideoSource('./samples/clip_01.mp4').catch((err) => {
        console.error('Demo clip failed:', err);
        this.pipStatus.textContent = err instanceof Error ? err.message : 'Video failed';
        this.pipStatus.classList.remove('hidden');
      });
    });

    // Local image/video upload
    const mediaInput = document.getElementById('input-media') as HTMLInputElement;
    mediaInput.addEventListener('change', () => {
      const file = mediaInput.files?.[0];
      if (!file) return;
      const url = URL.createObjectURL(file);
      if (file.type.startsWith('image/')) {
        void this.startImageSource(url).catch((err) => {
          console.error('Image load failed:', err);
          this.pipStatus.textContent = 'Image failed';
          this.pipStatus.classList.remove('hidden');
        });
      } else {
        void this.startVideoSource(url).catch((err) => {
          console.error('Video load failed:', err);
          this.pipStatus.textContent = 'Video failed';
          this.pipStatus.classList.remove('hidden');
        });
      }
      mediaInput.value = '';
    });

    // Sample buttons inside drawer
    document.querySelectorAll<HTMLButtonElement>('.sample-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const type = btn.dataset.sampleType;
        const src = btn.dataset.sampleSrc!;
        const task =
          type === 'image' ? this.startImageSource(src) : this.startVideoSource(src);
        void task.catch((err) => {
          console.error('Sample failed:', err);
          this.pipStatus.textContent = 'Sample failed';
          this.pipStatus.classList.remove('hidden');
        });
      });
    });

    // Tracker Mode segmented switcher (GNM HQ vs Turbo 60 MediaPipe)
    this.btnModeGnm?.addEventListener('click', () => {
      void this.setTrackerMode('gnm');
    });
    this.btnModeTurbo?.addEventListener('click', () => {
      void this.setTrackerMode('turbo');
    });

    // Zero / Calibrate neutral head & gaze pose
    document.getElementById('btn-calibrate')?.addEventListener('click', () => {
      this.tracker?.calibrateNeutral();
      // A photo is only processed once, so show it again relative to the new neutral.
      if (this.inputMode === 'image') {
        this.pendingImageFrame = true;
        this.startInferenceLoop();
      }
    });

    // PiP expand/collapse
    document.getElementById('btn-pip-toggle')?.addEventListener('click', () => {
      this.pipContainer.classList.toggle('expanded');
    });

    // Drawer toggle & tabs
    const btnDrawer = document.getElementById('btn-drawer') as HTMLButtonElement;
    const toggleDrawer = (open: boolean) => {
      this.drawer.classList.toggle('open', open);
      appShell.classList.toggle('drawer-open', open);
      this.drawer.setAttribute('aria-hidden', String(!open));
      btnDrawer.setAttribute('aria-expanded', String(open));
      if (open) this.rigControls.refreshUi();
    };
    btnDrawer.addEventListener('click', () => toggleDrawer(!this.drawer.classList.contains('open')));
    document.getElementById('btn-close-drawer')?.addEventListener('click', () => toggleDrawer(false));

    document.querySelectorAll<HTMLButtonElement>('.tab-btn').forEach((tab) => {
      tab.addEventListener('click', () => {
        const target = tab.dataset.tab!;
        document.querySelectorAll('.tab-btn').forEach((t) => {
          const active = t === tab;
          t.classList.toggle('active', active);
          t.setAttribute('aria-selected', String(active));
        });
        document.getElementById('tab-tracking')!.classList.toggle('active', target === 'tracking');
        document.getElementById('tab-rig')!.classList.toggle('active', target === 'rig');
      });
    });

    // Tracking checkboxes & sliders
    this.chkMirror.addEventListener('change', () => {
      this.mirror = this.chkMirror.checked;
      this.updateMirrorClasses();
    });

    const chkLandmarks = document.getElementById('chk-landmarks') as HTMLInputElement;
    chkLandmarks.addEventListener('change', () => {
      this.showLandmarks = chkLandmarks.checked;
      if (!this.showLandmarks) this.overlay?.clear();
    });

    const chkPost = document.getElementById('chk-postprocess') as HTMLInputElement;
    chkPost.addEventListener('change', () => {
      this.enablePostprocess = chkPost.checked;
      this.syncTrackerOptions();
    });

    const chkId = document.getElementById('chk-identity') as HTMLInputElement;
    chkId.addEventListener('change', () => {
      this.calibrateIdentity = chkId.checked;
      this.syncTrackerOptions();
    });

    if (this.chkThermalPacing) {
      this.chkThermalPacing.checked = this.thermalGovernor.isEnabled();
      this.chkThermalPacing.addEventListener('change', () => {
        this.thermalGovernor.setEnabled(this.chkThermalPacing!.checked);
        this.nextAllowedInferAt = 0;
      });
    }

    this.chkManual.addEventListener('change', () => {
      this.manualMode = this.chkManual.checked;
    });

    this.chkForceWasm.addEventListener('change', () => {
      void this.switchBackend(!this.chkForceWasm.checked);
    });

    const rngSmooth = document.getElementById('rng-smoothing') as HTMLInputElement;
    const valSmooth = document.getElementById('val-smoothing')!;
    rngSmooth.addEventListener('input', () => {
      this.temporalSmoothness = Number(rngSmooth.value);
      valSmooth.textContent = this.temporalSmoothness.toFixed(2);
      this.avatarScene.setRenderSmoothing(this.temporalSmoothness);
      this.syncTrackerOptions();
    });

    const rngGain = document.getElementById('rng-gain') as HTMLInputElement;
    const valGain = document.getElementById('val-gain')!;
    rngGain.addEventListener('input', () => {
      this.expressionGain = Number(rngGain.value);
      valGain.textContent = `${this.expressionGain.toFixed(2)}×`;
      this.syncTrackerOptions();
    });
  }

  private async showAvatar(url: string, name: string): Promise<boolean> {
    try {
      await this.avatarScene.loadAvatar(url);
      return true;
    } catch (err) {
      console.error(`Failed to load avatar ${name}:`, err);
      this.pipStatus.textContent = `Could not load ${name}`;
      this.pipStatus.classList.remove('hidden');
      return false;
    }
  }

  private updateMirrorClasses(): void {
    const mirrorPreview = this.mirror && this.inputMode === 'camera';
    this.videoEl.classList.toggle('mirrored', mirrorPreview);
    this.imageEl.classList.toggle('mirrored', mirrorPreview);
    this.overlayCanvas.classList.toggle('mirrored', mirrorPreview);
  }

  stopCurrentInput(): void {
    this.inferenceLoopToken++;
    this.inferenceActive = false;
    this.inputMode = 'none';
    this.avatarScene.setTrackingActive(false);

    this.inputAbort?.abort();
    this.inputAbort = null;
    this.cameraOpening = false;
    this.camera?.stop();
    this.camera = null;
    if (this.inputBlobUrl) URL.revokeObjectURL(this.inputBlobUrl);
    this.inputBlobUrl = null;
    this.videoEl.pause();
    this.videoEl.srcObject = null;
    this.videoEl.removeAttribute('src');
    this.videoEl.load();
    this.videoEl.classList.remove('hidden');
    this.imageEl.classList.add('hidden');
    this.overlay?.clear();

    this.pipStatus.textContent = 'No input active';
    this.pipStatus.classList.remove('hidden');
    this.btnCamera.classList.remove('live');
    this.btnCameraLabel.textContent = 'Start Camera';
    this.fpsReadout.textContent = '-- fps';
    this.latencyReadout.textContent = '-- ms';
  }

  /** Replaces the current input. The returned signal aborts when this one is replaced in turn. */
  private beginInput(status: string, src?: string): AbortSignal {
    this.stopCurrentInput();
    if (src?.startsWith('blob:')) this.inputBlobUrl = src;
    this.pipStatus.textContent = status;
    this.inputAbort = new AbortController();
    return this.inputAbort.signal;
  }

  /** Resolves on `event`, and rejects if loading fails or the input is replaced meanwhile. */
  private waitForMedia(
    el: HTMLVideoElement | HTMLImageElement,
    event: 'loadeddata' | 'load',
    src: string,
    signal: AbortSignal
  ): Promise<void> {
    return new Promise((resolve, reject) => {
      const done = new AbortController();
      const settle = (finish: () => void) => () => {
        done.abort();
        finish();
      };
      const opts = { signal: done.signal };
      el.addEventListener(event, settle(resolve), opts);
      el.addEventListener('error', settle(() => reject(new Error(`Could not load ${src}`))), opts);
      signal.addEventListener('abort', settle(() => reject(signal.reason)), opts);
      el.src = src;
    });
  }

  async startCamera(): Promise<void> {
    const signal = this.beginInput('Opening camera…');
    this.cameraOpening = true;
    this.btnCameraLabel.textContent = 'Cancel';

    try {
      this.videoEl.loop = false;
      const camera = await openCameraStream(this.videoEl, {
        facingMode: this.facingMode,
        frameRate: this.trackerMode === 'turbo' || !this.isMobile ? 60 : 30,
        signal,
      });
      if (signal.aborted) {
        camera.stop();
        return;
      }
      this.camera = camera;
      this.cameraOpening = false;
      this.inputMode = 'camera';
      this.manualMode = false;
      this.chkManual.checked = false;
      this.mirror = this.facingMode === 'user';
      this.chkMirror.checked = this.mirror;
      this.updateMirrorClasses();

      this.pipStatus.classList.add('hidden');
      this.btnCamera.classList.add('live');
      this.btnCameraLabel.textContent = 'Stop Camera';

      this.resetTrackers();
      this.avatarScene.setTrackingActive(true);
      this.startInferenceLoop();
    } catch (err) {
      // Stopped or replaced while opening: whatever did that already updated the UI.
      if (signal.aborted) return;
      this.stopCurrentInput();
      this.pipStatus.textContent = err instanceof Error ? err.message : 'Camera permission denied';
    }
  }

  async startVideoSource(src: string): Promise<void> {
    const signal = this.beginInput('Loading video…', src);
    this.videoEl.loop = true;
    this.videoEl.muted = true;
    this.videoEl.playsInline = true;
    try {
      await this.waitForMedia(this.videoEl, 'loadeddata', src, signal);
      await this.videoEl.play();
    } catch (err) {
      if (signal.aborted) return;
      throw err;
    }
    if (signal.aborted) return;

    this.inputMode = 'video';
    this.manualMode = false;
    this.chkManual.checked = false;
    this.mirror = false;
    this.chkMirror.checked = false;
    this.updateMirrorClasses();
    this.pipStatus.classList.add('hidden');

    this.resetTrackers();
    this.avatarScene.setTrackingActive(true);
    this.startInferenceLoop();
  }

  async startImageSource(src: string): Promise<void> {
    const signal = this.beginInput('Loading image…', src);
    try {
      await this.waitForMedia(this.imageEl, 'load', src, signal);
    } catch (err) {
      if (signal.aborted) return;
      throw err;
    }

    this.videoEl.classList.add('hidden');
    this.imageEl.classList.remove('hidden');
    this.inputMode = 'image';
    this.manualMode = false;
    this.chkManual.checked = false;
    this.mirror = false;
    this.chkMirror.checked = false;
    this.updateMirrorClasses();
    this.pipStatus.classList.add('hidden');

    this.resetTrackers();
    this.pendingImageFrame = true;
    this.startInferenceLoop();
  }

  private resetTrackers(): void {
    this.tracker?.reset();
    this.resetPacing();
  }

  private resetPacing(): void {
    this.thermalGovernor.reset();
    this.nextAllowedInferAt = 0;
    this.frameTimes = [];
  }

  private startInferenceLoop(): void {
    const token = ++this.inferenceLoopToken;
    this.inferenceActive = true;
    let lastVideoTime = -1;
    let lastInferEnd = 0;
    let videoFrameSeq = 0;
    let lastProcessedSeq = -1;
    let stepInFlight = false;
    let cooldownTimer: number | null = null;

    const vidWithRvfc = this.videoEl as HTMLVideoElement & {
      requestVideoFrameCallback?: (cb: () => void) => number;
    };
    const hasRvfc = typeof vidWithRvfc.requestVideoFrameCallback === 'function';

    const kick = () => {
      if (!this.inferenceActive || token !== this.inferenceLoopToken || stepInFlight) return;
      const waitMs = this.nextAllowedInferAt - performance.now();
      if (waitMs > 1.5) {
        if (cooldownTimer === null) {
          cooldownTimer = window.setTimeout(() => {
            cooldownTimer = null;
            kick();
          }, waitMs);
        }
        return;
      }
      void step();
    };

    // Keep requestVideoFrameCallback continuously armed while video/camera is active
    // so frames arriving DURING GPU inference or thermal cooldown are tracked immediately
    // as soon as the next inference slot opens.
    if ((this.inputMode === 'camera' || this.inputMode === 'video') && hasRvfc) {
      const onVideoFrame = () => {
        if (!this.inferenceActive || token !== this.inferenceLoopToken) return;
        videoFrameSeq++;
        vidWithRvfc.requestVideoFrameCallback!(onVideoFrame);
        kick();
      };
      vidWithRvfc.requestVideoFrameCallback!(onVideoFrame);
    }

    const scheduleFallback = () => {
      if (!this.inferenceActive || token !== this.inferenceLoopToken) return;
      if ((this.inputMode === 'camera' || this.inputMode === 'video') && hasRvfc) {
        // If a newer frame already arrived while GPU was busy, schedule after any
        // thermal cooldown (or yield 0ms so Three.js / compositor can paint cleanly).
        if (videoFrameSeq !== lastProcessedSeq) {
          const waitMs = Math.max(0, this.nextAllowedInferAt - performance.now());
          if (cooldownTimer === null) {
            cooldownTimer = window.setTimeout(() => {
              cooldownTimer = null;
              kick();
            }, waitMs);
          }
        }
        // Otherwise stay idle until onVideoFrame wakes us cleanly at the next camera frame.
      } else {
        requestAnimationFrame(kick);
      }
    };

    const step = async () => {
      if (!this.inferenceActive || token !== this.inferenceLoopToken || stepInFlight) return;
      stepInFlight = true;

      try {
        if (document.hidden) {
          setTimeout(() => {
            stepInFlight = false;
            kick();
          }, 250);
          return;
        }

        if (!this.isReady()) {
          setTimeout(() => {
            stepInFlight = false;
            kick();
          }, 120);
          return;
        }

        if (this.inputMode === 'image') {
          if (this.pendingImageFrame) {
            this.pendingImageFrame = false;
            await this.processSingleFrame(
              this.imageEl,
              this.imageEl.naturalWidth,
              this.imageEl.naturalHeight,
              true,
              () => token === this.inferenceLoopToken
            );
          }
          stepInFlight = false;
          return;
        }

        if (
          (this.inputMode === 'camera' || this.inputMode === 'video') &&
          this.videoEl.readyState >= 2 &&
          this.videoEl.videoWidth > 0
        ) {
          const curTime = this.videoEl.currentTime;
          const now = performance.now();
          const seqAtStart = videoFrameSeq;
          const minGap = this.trackerMode === 'turbo' || !this.isMobile ? 15 : 33;
          const isNewFrame = hasRvfc
            ? seqAtStart !== lastProcessedSeq
            : curTime !== lastVideoTime || now - lastInferEnd >= minGap;
          if (isNewFrame) {
            lastVideoTime = curTime;
            lastProcessedSeq = seqAtStart;
            const res = await this.processSingleFrame(
              this.videoEl,
              this.videoEl.videoWidth,
              this.videoEl.videoHeight,
              false,
              () => token === this.inferenceLoopToken
            );
            lastInferEnd = performance.now();
            this.nextAllowedInferAt = res.cooldownMs > 0 ? lastInferEnd + res.cooldownMs : 0;
          }
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        console.error('[GNM Tracker] Frame inference error:', err);
        this.diagStatus.textContent = msg.slice(0, 64);

        // The tracker already moves to a new GPU device or to WASM by itself, so an error that
        // reaches this point will probably repeat. Don't retry it at full frame rate.
        this.nextAllowedInferAt = performance.now() + 500;
      }

      stepInFlight = false;
      scheduleFallback();
    };

    kick();
  }

  private async processSingleFrame(
    source: HTMLVideoElement | HTMLImageElement,
    srcW: number,
    srcH: number,
    isStaticImage: boolean,
    isCurrent: () => boolean = () => true
  ): Promise<{ glrMs: number; totalMs: number; cooldownMs: number }> {
    const tracker = this.tracker;
    if (!tracker) return { glrMs: 0, totalMs: 0, cooldownMs: 0 };

    const frameStart = performance.now();
    const frame = await tracker.predict(source, {
      staticImage: isStaticImage,
      width: srcW,
      height: srcH,
    });
    // The input was stopped or replaced meanwhile: this face is not on screen any more.
    if (!isCurrent()) return { glrMs: 0, totalMs: 0, cooldownMs: 0 };

    if (this.showLandmarks) this.drawLandmarks(frame);
    if (frame.valid && !this.manualMode) this.showPose(frame, isStaticImage);

    const { inferenceMs, fitMs, mapMs } = frame.metrics;
    const totalMs = performance.now() - frameStart;
    const isGnm = frame.mode === 'gnm';
    // Turbo is light enough to run without pacing.
    const cooldownMs =
      isGnm && !isStaticImage ? this.thermalGovernor.recordFrame(inferenceMs, totalMs) : 0;

    this.updateFrameRate(totalMs, isStaticImage);
    this.showFrameDiagnostics(frame);
    this.frameMetricsListener?.({
      t: performance.now(),
      glrMs: inferenceMs,
      fitMs,
      mapMs,
      totalMs,
      sigma: frame.medianSigma,
      valid: frame.valid,
    });
    return { glrMs: inferenceMs, totalMs, cooldownMs };
  }

  private drawLandmarks(frame: TrackingFrame): void {
    const { landmarks2d, landmarkCount, sourceWidth, sourceHeight } = frame;
    if (frame.mode === 'turbo') {
      this.overlay?.drawMediaPipeLandmarks(landmarks2d, landmarkCount, sourceWidth, sourceHeight);
      return;
    }
    this.overlay?.draw(
      { valid: frame.valid, imageCoords: landmarks2d, normalizedSigmas: frame.landmarkSigmas },
      sourceWidth,
      sourceHeight
    );
  }

  private showPose(frame: TrackingFrame, immediate: boolean): void {
    const { openxrWeights, headRotVec, leftEyeRotVec, rightEyeRotVec } = frame;
    this.avatarScene.setPose(
      { openxrWeights, headRotVec, leftEyeRotVec, rightEyeRotVec, mirror: this.mirror },
      immediate
    );

    // The rig sliders edit the avatar's own channels, so they follow the mirrored pose.
    const flip = (v: Float32Array) => (this.mirror ? new Float32Array([v[0], -v[1], -v[2]]) : v);
    this.rigControls.syncFromTracking({
      weights: this.mirror ? mirrorOpenXrWeights(openxrWeights) : openxrWeights,
      headRotVec: flip(headRotVec),
      leftEyeRotVec: flip(this.mirror ? rightEyeRotVec : leftEyeRotVec),
      rightEyeRotVec: flip(this.mirror ? leftEyeRotVec : rightEyeRotVec),
    });

    // Update slider readouts at ~12 Hz when the OpenXR Rig drawer is open
    const now = performance.now();
    if (this.drawer.classList.contains('open') && now - this.lastUiSync > 80) {
      this.rigControls.refreshUi();
      this.lastUiSync = now;
    }
  }

  private showFrameDiagnostics(frame: TrackingFrame): void {
    const { inferenceMs, fitMs, mapMs } = frame.metrics;
    this.diagGlrMs.textContent = `${inferenceMs.toFixed(1)} ms`;

    if (frame.mode === 'turbo') {
      this.diagFitMs.textContent = '--';
      this.diagMapMs.textContent = '--';
      this.diagSigma.textContent = frame.valid ? 'MP-478' : 'searching';
      this.diagStatus.textContent = frame.valid ? 'Turbo 60' : 'Searching face…';
      return;
    }
    if (!frame.valid) {
      this.diagSigma.textContent = Number.isFinite(frame.medianSigma)
        ? `searching (${frame.medianSigma.toFixed(3)})`
        : 'searching';
      this.diagStatus.textContent = 'Searching face…';
      return;
    }
    this.diagFitMs.textContent = `${fitMs.toFixed(2)} ms`;
    this.diagMapMs.textContent = `${mapMs.toFixed(2)} ms`;
    this.diagSigma.textContent = frame.medianSigma.toFixed(4);
    const gov = this.thermalGovernor.getStatusSummary();
    const govTag = gov.state === 'off' ? '' : ` · ${gov.state}`;
    this.diagStatus.textContent =
      (this.tracker?.backendInfo?.zeroCopyVideo ? 'Tracking (GPUNorm)' : 'Tracking') + govTag;
  }

  private updateFrameRate(totalMs: number, isStaticImage: boolean): void {
    const now = performance.now();
    this.frameTimes.push(now);
    while (this.frameTimes.length > 0 && now - this.frameTimes[0] > 1000) {
      this.frameTimes.shift();
    }
    this.fpsReadout.textContent = isStaticImage ? 'static' : `${this.frameTimes.length} fps`;
    this.latencyReadout.textContent = `${totalMs.toFixed(1)} ms`;
  }

  isReady(): boolean {
    return !this.switchingMode && Boolean(this.tracker?.backendInfo);
  }

  getDiagnosticsSnapshot(): Record<string, unknown> {
    return {
      trackerMode: this.trackerMode,
      mpDelegate:
        this.trackerMode !== 'turbo' || !this.tracker?.backendInfo
          ? null
          : this.tracker.backendInfo.accelerator === 'webgl'
            ? 'GPU'
            : 'CPU',
      inputMode: this.inputMode,
      fps: this.fpsReadout.textContent,
      latency: this.latencyReadout.textContent,
      glrBackend: this.diagGlr.textContent,
      mapperBackend: this.diagMapper.textContent,
      webgpuNote: this.diagWebGpuNote.textContent,
      glrMs: this.diagGlrMs.textContent,
      fitMs: this.diagFitMs.textContent,
      mapMs: this.diagMapMs.textContent,
      sigma: this.diagSigma.textContent,
      status: this.diagStatus.textContent,
      rendererBackend: this.avatarScene.rendererBackend,
      zeroCopyGpuNorm: this.tracker?.backendInfo?.zeroCopyVideo ?? false,
      showLandmarks: this.showLandmarks,
      thermalGovernor: this.thermalGovernor.getStatusSummary(),
    };
  }

  async setDebugOptions(opts: {
    showLandmarks?: boolean;
    mirror?: boolean;
    enablePostprocess?: boolean;
    calibrateIdentity?: boolean;
    thermalPacing?: boolean;
    forceWasm?: boolean;
  }): Promise<void> {
    if (typeof opts.showLandmarks === 'boolean') {
      this.showLandmarks = opts.showLandmarks;
      const el = document.getElementById('chk-landmarks') as HTMLInputElement | null;
      if (el) el.checked = opts.showLandmarks;
      if (!opts.showLandmarks) this.overlay?.clear();
    }
    if (typeof opts.mirror === 'boolean') {
      this.mirror = opts.mirror;
      this.chkMirror.checked = opts.mirror;
      this.updateMirrorClasses();
    }
    if (typeof opts.enablePostprocess === 'boolean') {
      this.enablePostprocess = opts.enablePostprocess;
    }
    if (typeof opts.calibrateIdentity === 'boolean') {
      this.calibrateIdentity = opts.calibrateIdentity;
    }
    this.syncTrackerOptions();
    if (typeof opts.thermalPacing === 'boolean') {
      this.thermalGovernor.setEnabled(opts.thermalPacing);
      if (this.chkThermalPacing) this.chkThermalPacing.checked = opts.thermalPacing;
      this.nextAllowedInferAt = 0;
    }
    if (typeof opts.forceWasm === 'boolean') {
      this.chkForceWasm.checked = opts.forceWasm;
      await this.switchBackend(!opts.forceWasm);
    }
  }

  async runFullPipelineBench(
    durationSec = 10,
    warmupFrames = 5,
    targetFps = 30
  ): Promise<{
    frames: number;
    elapsedSec: number;
    effectiveFps: number;
  }> {
    const signal = this.beginInput('Loading image…');
    await this.waitForMedia(this.imageEl, 'load', './samples/image_01.jpg', signal);
    this.videoEl.classList.add('hidden');
    this.imageEl.classList.remove('hidden');
    this.pipStatus.classList.add('hidden');
    this.resetTrackers();
    this.avatarScene.setTrackingActive(true);

    const w = this.imageEl.naturalWidth;
    const h = this.imageEl.naturalHeight;
    for (let i = 0; i < warmupFrames; i++) {
      await this.processSingleFrame(this.imageEl, w, h, false);
    }

    const frameBudgetMs = targetFps > 0 ? 1000 / targetFps : 0;
    const start = performance.now();
    const endAt = start + durationSec * 1000;
    let frames = 0;
    while (performance.now() < endAt) {
      const fStart = performance.now();
      const res = await this.processSingleFrame(this.imageEl, w, h, false);
      frames++;
      const capRem = frameBudgetMs > 0 ? frameBudgetMs - (performance.now() - fStart) : 0;
      const waitMs = Math.max(capRem, res.cooldownMs);
      if (waitMs > 1.5 || this.trackerMode === 'turbo') {
        await new Promise((r) => setTimeout(r, waitMs > 1.5 ? waitMs : 0));
      }
    }
    const elapsedSec = (performance.now() - start) / 1000;
    this.avatarScene.setTrackingActive(false);
    return {
      frames,
      elapsedSec: Number(elapsedSec.toFixed(2)),
      effectiveFps: Number((frames / Math.max(0.1, elapsedSec)).toFixed(2)),
    };
  }

  async disposeGlr(): Promise<void> {
    this.stopCurrentInput();
    const old = this.tracker;
    this.tracker = null;
    this.trackerPromise = null;
    await old?.dispose();
  }

  setFrameMetricsListener(cb: ((sample: FrameMetricSample) => void) | null): void {
    this.frameMetricsListener = cb;
  }
}

if (import.meta.env.DEV && new URLSearchParams(window.location.search).get('remote') === '1') {
  const benchOnly = new URLSearchParams(window.location.search).get('benchonly') === '1';
  void import('./dev/remoteAgent').then(async (mod) => {
    await mod.initRemotePreBootstrap();
    const app = benchOnly ? null : new GnmWebApp();
    mod.attachRemoteDebugAgent(app);
  });
} else {
  new GnmWebApp();
}
