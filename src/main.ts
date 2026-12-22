import './styles/main.css';
import { OpenXRAvatarScene } from './avatar/openxrAvatarScene';
import { GnmLandmarkFitter } from './gnm/gnmFitter';
import { GnmLandmarkModel, loadGnmLandmarkModel } from './gnm/gnmLandmarkModel';
import { OpenXRSignalPostprocessor } from './gnm/openxrPostprocess';
import { GlrPredictor } from './inference/glrPredictor';
import { HF_MODEL_URLS, fetchCachedBinary } from './inference/modelCache';
import { OpenXRExpressionMapper } from './inference/openxrMapper';
import { ThermalGovernor } from './inference/thermalGovernor';
import type { MediaPipeTurboTracker } from './inference/mediapipeTracker';
import { LandmarkOverlayRenderer } from './ui/landmarkOverlay';
import { OpenXRRigControls } from './ui/rigControls';
import type { FrameMetricSample } from './dev/remoteAgent';

type InputMode = 'none' | 'camera' | 'video' | 'image';
type TrackerMode = 'gnm' | 'turbo';

class GnmWebApp {
  private readonly avatarScene: OpenXRAvatarScene;
  private readonly rigControls: OpenXRRigControls;
  private readonly isMobile = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent);
  private readonly thermalGovernor = new ThermalGovernor(this.isMobile, false);

  private trackerMode: TrackerMode =
    new URLSearchParams(window.location.search).get('mode') === 'turbo' ? 'turbo' : 'gnm';
  private landmarkModel: GnmLandmarkModel | null = null;
  private glr: GlrPredictor | null = null;
  private mapper: OpenXRExpressionMapper | null = null;
  private fitter: GnmLandmarkFitter | null = null;
  private mpTracker: MediaPipeTurboTracker | null = null;
  private overlay: LandmarkOverlayRenderer | null = null;
  private readonly postprocessor = new OpenXRSignalPostprocessor();
  private gnmInitPromise: Promise<void> | null = null;
  private mpInitPromise: Promise<MediaPipeTurboTracker> | null = null;

  private inputMode: InputMode = 'none';
  private facingMode: 'user' | 'environment' = 'user';
  private mediaStream: MediaStream | null = null;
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
  private switchingBackend = false;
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
      const sharedGpuDevice = await this.avatarScene.init();
      this.overlay = new LandmarkOverlayRenderer(this.overlayCanvas);

      // When no ?mode= override is provided, auto-pick GNM HQ on WebGPU shader-f16 GPUs
      // and Turbo 60 on devices without WebGPU shader-f16 (Firefox, older laptops/Android, CPU-only)
      // so EVERY computer & phone launches at smooth real-time FPS out of the box.
      const explicitMode = new URLSearchParams(window.location.search).get('mode');
      if (!explicitMode && !this.chkForceWasm.checked) {
        let hasWebGpuF16 = Boolean(sharedGpuDevice?.features.has('shader-f16'));
        if (!hasWebGpuF16) {
          try {
            const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
            const adapter = gpu
              ? await gpu.requestAdapter({ powerPreference: 'high-performance' })
              : null;
            hasWebGpuF16 = Boolean(adapter?.features.has('shader-f16'));
          } catch {
            hasWebGpuF16 = false;
          }
        }
        if (!hasWebGpuF16) {
          this.trackerMode = 'turbo';
          this.syncModeButtons();
        }
      }

      if (this.trackerMode === 'turbo') {
        this.avatarScene.setTargetRenderFps(60);
        this.setLoader(
          35,
          'Loading MediaPipe Turbo 60 FPS…',
          'Self-hosted WASM SIMD Face Landmarker · zero backend'
        );
        await this.ensureMediaPipeTracker();
      } else {
        this.avatarScene.setTargetRenderFps(this.isMobile ? 30 : 60);
        await this.ensureGnmEngine(sharedGpuDevice);
      }
      this.updateBackendUi();

      this.setLoader(100, 'Ready — 100% on-device', 'Tap Start Camera or Demo Clip to begin');
      setTimeout(() => {
        this.loaderBanner.classList.add('done');
      }, 650);

      // Expose debug hook for automated browser verification
      (window as unknown as Record<string, unknown>).__gnmApp = this;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.error('[GNM-JS] Initialization failed:', err);
      this.runtimeBadge.textContent = 'Load Error';
      this.diagStatus.textContent = msg;
      this.setLoader(0, 'Model initialization failed', msg);
    }
  }

  private ensureGnmEngine(sharedGpuDevice: GPUDevice | null): Promise<void> {
    if (this.glr && this.mapper && this.fitter) return Promise.resolve();
    if (this.gnmInitPromise) return this.gnmInitPromise;

    this.gnmInitPromise = (async () => {
      this.setLoader(5, 'Loading GNM v4.0 landmark basis…', 'Fetching 876 KB 729-vertex head basis');
      if (!this.landmarkModel) {
        this.landmarkModel = await loadGnmLandmarkModel('./data');
        this.fitter = new GnmLandmarkFitter(this.landmarkModel);
        this.overlay?.setGnmModel(this.landmarkModel);
      }

      // Probe whether native WebGPU shader-f16 is available so we skip ORT/WASM completely
      let supportsWgslF16 = false;
      if (!this.chkForceWasm.checked) {
        if (sharedGpuDevice?.features.has('shader-f16')) {
          supportsWgslF16 = true;
        } else {
          try {
            const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
            const adapter = gpu ? await gpu.requestAdapter({ powerPreference: 'high-performance' }) : null;
            supportsWgslF16 = Boolean(adapter?.features.has('shader-f16'));
          } catch {
            supportsWgslF16 = false;
          }
        }
      }

      let mapperLoaded = 0;
      let mapperTotal = 2_710_000;
      let glrLoaded = 0;
      let glrTotal = 16_660_000;

      const updateDownloadProgress = (fromCache: boolean) => {
        const pct = Math.min(82, 10 + Math.round(((mapperLoaded + glrLoaded) / (mapperTotal + glrTotal)) * 72));
        const mbDone = ((mapperLoaded + glrLoaded) / 1e6).toFixed(1);
        const mbAll = ((mapperTotal + glrTotal) / 1e6).toFixed(1);
        this.setLoader(
          pct,
          fromCache ? 'Restoring cached GNM v4 models…' : 'Downloading GNM v4 FP16 models…',
          `${mbDone} / ${mbAll} MB · 100% client-side (cached after first load)`
        );
      };

      const mapperPromise = fetchCachedBinary(HF_MODEL_URLS.expressionMapper, (p) => {
        mapperLoaded = p.loaded;
        mapperTotal = Math.max(p.total, mapperTotal);
        updateDownloadProgress(p.fromCache);
      });

      let wgslPlan: import('./inference/wgsl/wgslGlrRunner').WgslModelPlan | null = null;
      let wgslWeights: Uint8Array | null = null;
      let preloadedOnnx: Uint8Array | null = null;

      if (supportsWgslF16) {
        const [mapperBytes, planBytes, weightBytes] = await Promise.all([
          mapperPromise,
          fetchCachedBinary(HF_MODEL_URLS.glrWgslPlan),
          fetchCachedBinary(HF_MODEL_URLS.glrWgslWeights, (p) => {
            glrLoaded = p.loaded;
            glrTotal = Math.max(p.total, glrTotal);
            updateDownloadProgress(p.fromCache);
          }),
        ]);
        wgslPlan = JSON.parse(new TextDecoder().decode(planBytes));
        wgslWeights = weightBytes;

        this.setLoader(86, 'Initializing OpenXR Expression Mapper…', 'Zero-WASM TypeScript MLP');
        this.mapper = await OpenXRExpressionMapper.create(mapperBytes);
        this.diagMapper.textContent = 'JS MLP';
      } else {
        const [mapperBytes, glrBytes] = await Promise.all([
          mapperPromise,
          fetchCachedBinary(HF_MODEL_URLS.glrOnnxFp16, (p) => {
            glrLoaded = p.loaded;
            glrTotal = Math.max(p.total, glrTotal);
            updateDownloadProgress(p.fromCache);
          }),
        ]);
        preloadedOnnx = glrBytes;

        this.setLoader(86, 'Initializing OpenXR Expression Mapper…', 'Zero-WASM TypeScript MLP');
        this.mapper = await OpenXRExpressionMapper.create(mapperBytes);
        this.diagMapper.textContent = 'JS MLP';
      }

      this.setLoader(
        92,
        supportsWgslF16 ? 'Compiling Pure WGSL FP16 GPU Engine…' : 'Compiling GLR FP16 (WebGPU / WASM)…',
        supportsWgslF16
          ? 'Zero-WASM 1-pass compute graph & face accuracy check'
          : 'Initializing ONNX Runtime Web & running face accuracy check'
      );
      const validationImg = await this.loadValidationImage();
      this.glr = await GlrPredictor.create({
        preferWebGpu: !this.chkForceWasm.checked,
        validationImage: validationImg,
        wgslPlan,
        wgslWeights,
        sharedGpuDevice,
        loadOnnxBytes: async () => preloadedOnnx ?? fetchCachedBinary(HF_MODEL_URLS.glrOnnxFp16),
      });
    })().catch((err) => {
      this.gnmInitPromise = null;
      throw err;
    });

    return this.gnmInitPromise;
  }

  private ensureMediaPipeTracker(): Promise<MediaPipeTurboTracker> {
    if (this.mpTracker) return Promise.resolve(this.mpTracker);
    if (this.mpInitPromise) return this.mpInitPromise;

    this.mpInitPromise = (async () => {
      const { MediaPipeTurboTracker } = await import('./inference/mediapipeTracker');
      const tracker = await MediaPipeTurboTracker.create();
      this.mpTracker = tracker;
      return tracker;
    })().catch((err) => {
      this.mpInitPromise = null;
      throw err;
    });

    return this.mpInitPromise;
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
      if (mode === 'turbo') {
        await this.ensureMediaPipeTracker();
      } else {
        await this.ensureGnmEngine(this.avatarScene.gpuDevice);
      }
      this.trackerMode = mode;
      this.avatarScene.setTargetRenderFps(mode === 'turbo' || !this.isMobile ? 60 : 30);
      this.resetTrackers();
      this.syncModeButtons();
      this.updateBackendUi();

      if (this.inputMode === 'image') {
        this.pendingImageFrame = true;
        this.startInferenceLoop();
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.error(`[GNM-JS] Failed to switch to ${mode}:`, err);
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
    if (this.trackerMode === 'turbo' && this.mpTracker) {
      this.runtimeBadge.textContent = this.mpTracker.shortBadgeLabel;
      this.diagGlr.textContent = this.mpTracker.backendLabel;
      this.diagMapper.textContent = 'ARKit→OpenXR (52→68)';
      this.diagWebGpuNote.textContent = `Avatar ${this.avatarScene.rendererBackend} 60Hz`;
      this.diagStatus.textContent = 'Ready';
      return;
    }
    if (!this.glr) return;
    this.diagGlr.textContent = this.glr.backendLabel;
    this.diagMapper.textContent = 'JS MLP';
    this.runtimeBadge.textContent = this.glr.shortBadgeLabel.startsWith('WGSL')
      ? this.glr.shortBadgeLabel
      : `ORT · ${this.glr.shortBadgeLabel}`;
    this.chkForceWasm.checked = this.glr.accelerator === 'wasm';
    const note =
      this.glr.fallbackReason ??
      (this.glr.accelerator === 'webgpu' ? 'Native GPU OK' : 'Manual WASM');
    this.diagWebGpuNote.textContent = `${note} · ${this.avatarScene.rendererBackend}`;
    this.diagStatus.textContent = 'Ready';
  }

  private async switchGlrBackend(preferWebGpu: boolean, reason?: string): Promise<void> {
    if (this.switchingBackend) return;
    this.switchingBackend = true;
    try {
      this.runtimeBadge.textContent = 'Switching…';
      this.diagStatus.textContent = reason ?? 'Recompiling GLR…';
      const old = this.glr;
      this.glr = null;
      await old?.dispose();

      let wgslPlan: import('./inference/wgsl/wgslGlrRunner').WgslModelPlan | null = null;
      let wgslWeights: Uint8Array | null = null;
      if (preferWebGpu) {
        try {
          const [planBytes, weightBytes] = await Promise.all([
            fetchCachedBinary(HF_MODEL_URLS.glrWgslPlan),
            fetchCachedBinary(HF_MODEL_URLS.glrWgslWeights),
          ]);
          wgslPlan = JSON.parse(new TextDecoder().decode(planBytes));
          wgslWeights = weightBytes;
        } catch {
          wgslPlan = null;
          wgslWeights = null;
        }
      }

      const validationImg = await this.loadValidationImage();
      this.glr = await GlrPredictor.create({
        preferWebGpu,
        validationImage: validationImg,
        wgslPlan,
        wgslWeights,
        sharedGpuDevice: this.avatarScene.gpuDevice,
        loadOnnxBytes: () => fetchCachedBinary(HF_MODEL_URLS.glrOnnxFp16),
      });
      this.updateBackendUi();
      if (reason) this.diagStatus.textContent = reason;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.error('[GNM-JS] Backend switch failed:', err);
      this.diagStatus.textContent = msg;
      this.runtimeBadge.textContent = 'Error';
    } finally {
      this.switchingBackend = false;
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
        try {
          await this.avatarScene.loadAvatar(`./avatars/${file}`);
        } catch (err) {
          console.error(`Failed to load avatar ${file}:`, err);
        }
      });
    });

    // Custom GLB upload
    const customGlbInput = document.getElementById('input-custom-glb') as HTMLInputElement;
    customGlbInput.addEventListener('change', async () => {
      const file = customGlbInput.files?.[0];
      if (!file) return;
      const blobUrl = URL.createObjectURL(file);
      try {
        document.querySelectorAll('.avatar-chip').forEach((c) => c.classList.remove('active'));
        await this.avatarScene.loadAvatar(blobUrl);
      } finally {
        URL.revokeObjectURL(blobUrl);
        customGlbInput.value = '';
      }
    });

    // Camera Start / Stop
    this.btnCamera.addEventListener('click', () => {
      if (this.inputMode === 'camera') {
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
      if (this.inputMode === 'camera') {
        void this.startCamera();
      }
    });

    // Bundled Demo Clip button
    document.getElementById('btn-sample-video')?.addEventListener('click', () => {
      void this.startVideoSource('./samples/clip_01.mp4', false).catch((err) => {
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
        void this.startVideoSource(url, true).catch((err) => {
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
          type === 'image' ? this.startImageSource(src) : this.startVideoSource(src, false);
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
      this.fitter?.calibrateNeutralPose();
      this.mpTracker?.calibrateNeutralPose();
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
    });

    const chkId = document.getElementById('chk-identity') as HTMLInputElement;
    chkId.addEventListener('change', () => {
      this.calibrateIdentity = chkId.checked;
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
      void this.switchGlrBackend(!this.chkForceWasm.checked);
    });

    const rngSmooth = document.getElementById('rng-smoothing') as HTMLInputElement;
    const valSmooth = document.getElementById('val-smoothing')!;
    rngSmooth.addEventListener('input', () => {
      this.temporalSmoothness = Number(rngSmooth.value);
      valSmooth.textContent = this.temporalSmoothness.toFixed(2);
      this.avatarScene.setRenderSmoothing(this.temporalSmoothness);
    });

    const rngGain = document.getElementById('rng-gain') as HTMLInputElement;
    const valGain = document.getElementById('val-gain')!;
    rngGain.addEventListener('input', () => {
      this.expressionGain = Number(rngGain.value);
      valGain.textContent = `${this.expressionGain.toFixed(2)}×`;
    });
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

    if (this.mediaStream) {
      for (const track of this.mediaStream.getTracks()) track.stop();
      this.mediaStream = null;
    }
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

  async startCamera(): Promise<void> {
    this.stopCurrentInput();
    if (!navigator.mediaDevices?.getUserMedia) {
      this.pipStatus.textContent = 'Camera requires HTTPS';
      return;
    }

    try {
      this.pipStatus.textContent = 'Opening camera…';
      this.pipStatus.classList.remove('hidden');

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: this.facingMode },
          width: { ideal: 640 },
          height: { ideal: 480 },
          frameRate: { ideal: this.trackerMode === 'turbo' || !this.isMobile ? 60 : 30 },
        },
        audio: false,
      });

      this.mediaStream = stream;
      this.videoEl.srcObject = stream;
      this.videoEl.loop = false;
      await this.videoEl.play();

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
      const msg = err instanceof Error ? err.message : 'Camera permission denied';
      this.pipStatus.textContent = msg;
      this.pipStatus.classList.remove('hidden');
    }
  }

  async startVideoSource(src: string, revokeOnEnd: boolean): Promise<void> {
    this.stopCurrentInput();
    this.pipStatus.textContent = 'Loading video…';
    this.pipStatus.classList.remove('hidden');

    this.videoEl.srcObject = null;
    this.videoEl.src = src;
    this.videoEl.loop = true;
    this.videoEl.muted = true;
    this.videoEl.playsInline = true;

    await new Promise<void>((resolve, reject) => {
      const onReady = () => {
        cleanup();
        resolve();
      };
      const onError = () => {
        cleanup();
        reject(new Error(`Could not load video: ${src}`));
      };
      const cleanup = () => {
        this.videoEl.removeEventListener('loadeddata', onReady);
        this.videoEl.removeEventListener('error', onError);
      };
      this.videoEl.addEventListener('loadeddata', onReady);
      this.videoEl.addEventListener('error', onError);
    });

    await this.videoEl.play();
    this.inputMode = 'video';
    this.manualMode = false;
    this.chkManual.checked = false;
    this.mirror = false;
    this.chkMirror.checked = false;
    this.updateMirrorClasses();
    this.pipStatus.classList.add('hidden');

    if (revokeOnEnd) {
      this.videoEl.onended = () => URL.revokeObjectURL(src);
    }

    this.resetTrackers();
    this.avatarScene.setTrackingActive(true);
    this.startInferenceLoop();
  }

  async startImageSource(src: string): Promise<void> {
    this.stopCurrentInput();
    this.pipStatus.textContent = 'Loading image…';
    this.pipStatus.classList.remove('hidden');

    await new Promise<void>((resolve, reject) => {
      this.imageEl.onload = () => resolve();
      this.imageEl.onerror = () => reject(new Error(`Could not load image: ${src}`));
      this.imageEl.src = src;
    });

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
    this.glr?.resetTracking();
    this.fitter?.reset();
    this.mpTracker?.resetTracking();
    this.postprocessor.reset();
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
              true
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
              false
            );
            lastInferEnd = performance.now();
            this.nextAllowedInferAt = res.cooldownMs > 0 ? lastInferEnd + res.cooldownMs : 0;
          }
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        console.error('[GNM-JS] Frame inference error:', err);
        this.diagStatus.textContent = msg.slice(0, 64);

        // If WebGPU throws mid-session (e.g. mobile Safari Metal error or device lost),
        // seamlessly switch GLR to CPU WASM and keep tracking alive.
        if (this.trackerMode === 'gnm' && this.glr?.accelerator === 'webgpu') {
          await this.switchGlrBackend(false, `WebGPU error → WASM`);
        }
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
    isStaticImage: boolean
  ): Promise<{ glrMs: number; totalMs: number; cooldownMs: number }> {
    const frameStart = performance.now();

    // Mode B: MediaPipe Face Landmarker Turbo (sustained 30-60 FPS, ~0.15 GFLOPs)
    if (this.trackerMode === 'turbo') {
      if (!this.mpTracker) {
        return { glrMs: 0, totalMs: 0, cooldownMs: 0 };
      }
      const mpPred = this.mpTracker.predictFrame(source, srcW, srcH, {
        expressionGain: this.expressionGain,
        smoothingAlpha: isStaticImage ? 0 : this.temporalSmoothness,
        staticRefine: isStaticImage,
      });

      if (this.showLandmarks) {
        this.overlay?.drawMediaPipeLandmarks(
          mpPred.imageCoords,
          mpPred.landmarkCount,
          srcW,
          srcH
        );
      }

      if (mpPred.valid && !this.manualMode) {
        this.avatarScene.setPose(
          {
            openxrWeights: mpPred.openxrWeights,
            headRotVec: mpPred.headRotVec,
            leftEyeRotVec: mpPred.leftEyeRotVec,
            rightEyeRotVec: mpPred.rightEyeRotVec,
            mirror: this.mirror,
          },
          isStaticImage
        );

        const now = performance.now();
        if (this.drawer.classList.contains('open') && now - this.lastUiSync > 80) {
          this.rigControls.syncSlidersFromWeights(mpPred.openxrWeights);
          this.lastUiSync = now;
        }
      }

      const totalMs = performance.now() - frameStart;
      this.updateFrameRate(totalMs, isStaticImage);
      this.diagGlrMs.textContent = `${mpPred.inferenceMs.toFixed(1)} ms`;
      this.diagFitMs.textContent = '0.00 ms';
      this.diagMapMs.textContent = '0.05 ms';
      this.diagSigma.textContent = mpPred.valid ? 'MP-478' : 'searching';
      this.diagStatus.textContent = mpPred.valid
        ? `Turbo 60 (${this.mpTracker.delegate})`
        : 'Searching face…';
      this.frameMetricsListener?.({
        t: performance.now(),
        glrMs: mpPred.inferenceMs,
        fitMs: 0,
        mapMs: 0,
        totalMs,
        sigma: 0,
        valid: mpPred.valid,
      });
      return { glrMs: mpPred.inferenceMs, totalMs, cooldownMs: 0 };
    }

    // Mode A: Google GNM HQ (729-pt + Tongue, Pure WGSL WebGPU)
    if (!this.glr || !this.mapper || !this.fitter) {
      return { glrMs: 0, totalMs: 0, cooldownMs: 0 };
    }

    const glrPred = await this.glr.predictFrame(source, srcW, srcH, {
      forceBootstrap: isStaticImage,
    });

    if (this.showLandmarks) {
      this.overlay?.draw(glrPred, srcW, srcH);
    }

    if (!glrPred.valid) {
      const totalMs = performance.now() - frameStart;
      const cooldownMs = isStaticImage
        ? 0
        : this.thermalGovernor.recordFrame(glrPred.inferenceMs, totalMs);
      this.updateFrameRate(totalMs, isStaticImage);
      this.diagGlrMs.textContent = `${glrPred.inferenceMs.toFixed(1)} ms`;
      this.diagSigma.textContent = Number.isFinite(glrPred.medianNormalizedSigma)
        ? `searching (${glrPred.medianNormalizedSigma.toFixed(3)})`
        : 'searching';
      this.frameMetricsListener?.({
        t: performance.now(),
        glrMs: glrPred.inferenceMs,
        fitMs: 0,
        mapMs: 0,
        totalMs,
        sigma: glrPred.medianNormalizedSigma,
        valid: false,
      });
      return { glrMs: glrPred.inferenceMs, totalMs, cooldownMs };
    }

    const fit = this.fitter.fit(glrPred.imageCoords, glrPred.imageSigmas, srcW, srcH, {
      calibrateIdentity: this.calibrateIdentity,
      temporalSmoothness: isStaticImage ? 0 : this.temporalSmoothness,
      expressionGain: this.expressionGain,
      staticRefine: isStaticImage,
    });

    const mapped = await this.mapper.map(fit.pcaExpression383);
    const finalOpenXr = this.postprocessor.process(
      mapped.weights,
      fit.leftEyeRotVec,
      fit.rightEyeRotVec,
      {
        enabled: this.enablePostprocess && !isStaticImage,
        smoothingAlpha: isStaticImage ? 0 : this.temporalSmoothness,
      }
    );

    if (!this.manualMode) {
      this.avatarScene.setPose(
        {
          openxrWeights: finalOpenXr,
          headRotVec: fit.headRotVec,
          leftEyeRotVec: fit.leftEyeRotVec,
          rightEyeRotVec: fit.rightEyeRotVec,
          mirror: this.mirror,
        },
        isStaticImage
      );

      // Update slider readouts at ~12 Hz when the OpenXR Rig drawer is open
      const now = performance.now();
      if (this.drawer.classList.contains('open') && now - this.lastUiSync > 80) {
        this.rigControls.syncSlidersFromWeights(finalOpenXr);
        this.lastUiSync = now;
      }
    }

    const totalMs = performance.now() - frameStart;
    const cooldownMs = isStaticImage
      ? 0
      : this.thermalGovernor.recordFrame(glrPred.inferenceMs, totalMs);
    this.updateFrameRate(totalMs, isStaticImage);
    this.diagGlrMs.textContent = `${glrPred.inferenceMs.toFixed(1)} ms`;
    this.diagFitMs.textContent = `${fit.fitMs.toFixed(2)} ms`;
    this.diagMapMs.textContent = `${mapped.mapMs.toFixed(2)} ms`;
    this.diagSigma.textContent = glrPred.medianNormalizedSigma.toFixed(4);
    const gov = this.thermalGovernor.getStatusSummary();
    const govTag = gov.state === 'off' ? '' : ` · ${gov.state}`;
    this.diagStatus.textContent =
      (this.glr.zeroCopyVideoActive ? 'Tracking (GPUNorm)' : 'Tracking') + govTag;
    this.frameMetricsListener?.({
      t: performance.now(),
      glrMs: glrPred.inferenceMs,
      fitMs: fit.fitMs,
      mapMs: mapped.mapMs,
      totalMs,
      sigma: glrPred.medianNormalizedSigma,
      valid: true,
    });
    return { glrMs: glrPred.inferenceMs, totalMs, cooldownMs };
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
    if (this.switchingBackend || this.switchingMode) return false;
    return this.trackerMode === 'turbo'
      ? Boolean(this.mpTracker)
      : Boolean(this.glr && this.mapper && this.fitter);
  }

  getDiagnosticsSnapshot(): Record<string, unknown> {
    return {
      trackerMode: this.trackerMode,
      mpDelegate: this.mpTracker?.delegate ?? null,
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
      zeroCopyGpuNorm: this.glr?.zeroCopyVideoActive ?? false,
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
    if (typeof opts.thermalPacing === 'boolean') {
      this.thermalGovernor.setEnabled(opts.thermalPacing);
      if (this.chkThermalPacing) this.chkThermalPacing.checked = opts.thermalPacing;
      this.nextAllowedInferAt = 0;
    }
    if (typeof opts.forceWasm === 'boolean') {
      this.chkForceWasm.checked = opts.forceWasm;
      await this.switchGlrBackend(!opts.forceWasm);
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
    this.stopCurrentInput();
    await new Promise<void>((resolve, reject) => {
      this.imageEl.onload = () => resolve();
      this.imageEl.onerror = () => reject(new Error('Failed to load ./samples/image_01.jpg'));
      this.imageEl.src = './samples/image_01.jpg';
    });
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
    const old = this.glr;
    this.glr = null;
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
