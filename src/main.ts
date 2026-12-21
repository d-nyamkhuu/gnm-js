import './styles/main.css';
import { OpenXRAvatarScene } from './avatar/openxrAvatarScene';
import { GnmLandmarkFitter } from './gnm/gnmFitter';
import { GnmLandmarkModel, loadGnmLandmarkModel } from './gnm/gnmLandmarkModel';
import { OpenXRSignalPostprocessor } from './gnm/openxrPostprocess';
import { GlrPredictor } from './inference/glrPredictor';
import { HF_MODEL_URLS, fetchCachedBinary } from './inference/modelCache';
import { OpenXRExpressionMapper } from './inference/openxrMapper';
import { LandmarkOverlayRenderer } from './ui/landmarkOverlay';
import { OpenXRRigControls } from './ui/rigControls';

type InputMode = 'none' | 'camera' | 'video' | 'image';

class GnmWebApp {
  private readonly avatarScene: OpenXRAvatarScene;
  private readonly rigControls: OpenXRRigControls;

  private landmarkModel: GnmLandmarkModel | null = null;
  private glr: GlrPredictor | null = null;
  private mapper: OpenXRExpressionMapper | null = null;
  private fitter: GnmLandmarkFitter | null = null;
  private overlay: LandmarkOverlayRenderer | null = null;
  private readonly postprocessor = new OpenXRSignalPostprocessor();

  private inputMode: InputMode = 'none';
  private facingMode: 'user' | 'environment' = 'user';
  private mediaStream: MediaStream | null = null;
  private inferenceActive = false;
  private inferenceLoopToken = 0;
  private pendingImageFrame = false;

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
  private readonly drawer = document.getElementById('controls-drawer')!;
  private readonly chkMirror = document.getElementById('chk-mirror') as HTMLInputElement;
  private readonly chkManual = document.getElementById('chk-manual-mode') as HTMLInputElement;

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

    try {
      this.setLoader(5, 'Loading GNM v4.0 landmark basis…', 'Fetching 876 KB 729-vertex head basis');
      this.landmarkModel = await loadGnmLandmarkModel('./data');
      this.fitter = new GnmLandmarkFitter(this.landmarkModel);
      this.overlay = new LandmarkOverlayRenderer(this.overlayCanvas, this.landmarkModel);

      // Download OpenXR mapper (2.7 MB from HF) and FP16 ONNX GLR (16.7 MB same-origin) with Cache API
      let mapperLoaded = 0;
      let mapperTotal = 2_710_000;
      let glrLoaded = 0;
      let glrTotal = 16_670_000;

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

      const [mapperBytes, glrBytes] = await Promise.all([
        fetchCachedBinary(HF_MODEL_URLS.expressionMapper, (p) => {
          mapperLoaded = p.loaded;
          mapperTotal = Math.max(p.total, mapperTotal);
          updateDownloadProgress(p.fromCache);
        }),
        fetchCachedBinary(HF_MODEL_URLS.glrOnnxFp16, (p) => {
          glrLoaded = p.loaded;
          glrTotal = Math.max(p.total, glrTotal);
          updateDownloadProgress(p.fromCache);
        }),
      ]);

      this.setLoader(86, 'Initializing OpenXR Expression Mapper…', 'Zero-WASM TypeScript MLP');
      this.mapper = await OpenXRExpressionMapper.create(mapperBytes);
      this.diagMapper.textContent = 'JS MLP';

      this.setLoader(
        92,
        'Compiling GLR FP16 (WebGPU / WASM)…',
        'Initializing ONNX Runtime Web & running face accuracy check'
      );
      const validationImg = await this.loadValidationImage();
      this.glr = await GlrPredictor.create(glrBytes, !this.chkForceWasm.checked, validationImg);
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

  private loadValidationImage(): Promise<HTMLImageElement | null> {
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => resolve(null);
      img.src = './samples/image_01.jpg';
    });
  }

  private updateBackendUi(): void {
    if (!this.glr) return;
    this.diagGlr.textContent = this.glr.backendLabel;
    this.runtimeBadge.textContent = `ORT · ${this.glr.shortBadgeLabel}`;
    this.chkForceWasm.checked = this.glr.accelerator === 'wasm';
    this.diagWebGpuNote.textContent =
      this.glr.fallbackReason ??
      (this.glr.accelerator === 'webgpu' ? 'Native GPU OK' : 'Manual WASM');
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

      const [glrBytes, validationImg] = await Promise.all([
        fetchCachedBinary(HF_MODEL_URLS.glrOnnxFp16),
        this.loadValidationImage(),
      ]);
      this.glr = await GlrPredictor.create(glrBytes, preferWebGpu, validationImg);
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

    // Zero / Calibrate neutral head & gaze pose
    document.getElementById('btn-calibrate')?.addEventListener('click', () => {
      this.fitter?.calibrateNeutralPose();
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
          frameRate: { ideal: 30 },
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
    this.postprocessor.reset();
    this.frameTimes = [];
  }

  private startInferenceLoop(): void {
    const token = ++this.inferenceLoopToken;
    this.inferenceActive = true;
    let lastVideoTime = -1;
    let lastInferEnd = 0;
    const vidWithRvfc = this.videoEl as HTMLVideoElement & {
      requestVideoFrameCallback?: (cb: () => void) => number;
    };
    const hasRvfc = typeof vidWithRvfc.requestVideoFrameCallback === 'function';

    const scheduleNext = () => {
      if (!this.inferenceActive || token !== this.inferenceLoopToken) return;
      if ((this.inputMode === 'camera' || this.inputMode === 'video') && hasRvfc) {
        vidWithRvfc.requestVideoFrameCallback!(() => void step());
      } else {
        requestAnimationFrame(() => void step());
      }
    };

    const step = async () => {
      if (!this.inferenceActive || token !== this.inferenceLoopToken) return;

      if (document.hidden) {
        setTimeout(() => void step(), 250);
        return;
      }

      if (!this.glr || !this.mapper || !this.fitter || this.switchingBackend) {
        setTimeout(() => void step(), 120);
        return;
      }

      try {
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
          return;
        }

        if (
          (this.inputMode === 'camera' || this.inputMode === 'video') &&
          this.videoEl.readyState >= 2 &&
          this.videoEl.videoWidth > 0
        ) {
          const curTime = this.videoEl.currentTime;
          const now = performance.now();
          // requestVideoFrameCallback already fires strictly once per decoded video frame;
          // only deduplicate via currentTime on the rAF fallback path!
          const isNewFrame = hasRvfc || curTime !== lastVideoTime || now - lastInferEnd >= 33;
          if (isNewFrame) {
            lastVideoTime = curTime;
            await this.processSingleFrame(
              this.videoEl,
              this.videoEl.videoWidth,
              this.videoEl.videoHeight,
              false
            );
            lastInferEnd = performance.now();
          }
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        console.error('[GNM-JS] Frame inference error:', err);
        this.diagStatus.textContent = msg.slice(0, 64);

        // If WebGPU throws mid-session (e.g. mobile Safari Metal error or device lost),
        // seamlessly switch GLR to CPU WASM and keep tracking alive.
        if (this.glr?.accelerator === 'webgpu') {
          await this.switchGlrBackend(false, `WebGPU error → WASM`);
        }
      }

      scheduleNext();
    };

    scheduleNext();
  }

  private async processSingleFrame(
    source: HTMLVideoElement | HTMLImageElement,
    srcW: number,
    srcH: number,
    isStaticImage: boolean
  ): Promise<void> {
    if (!this.glr || !this.mapper || !this.fitter) return;

    const frameStart = performance.now();
    const glrPred = await this.glr.predictFrame(source, srcW, srcH, {
      forceBootstrap: isStaticImage,
    });

    if (this.showLandmarks) {
      this.overlay?.draw(glrPred, srcW, srcH);
    }

    if (!glrPred.valid) {
      const totalMs = performance.now() - frameStart;
      this.updateFrameRate(totalMs, isStaticImage);
      this.diagGlrMs.textContent = `${glrPred.inferenceMs.toFixed(1)} ms`;
      this.diagSigma.textContent = Number.isFinite(glrPred.medianNormalizedSigma)
        ? `searching (${glrPred.medianNormalizedSigma.toFixed(3)})`
        : 'searching';
      return;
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
    this.updateFrameRate(totalMs, isStaticImage);
    this.diagGlrMs.textContent = `${glrPred.inferenceMs.toFixed(1)} ms`;
    this.diagFitMs.textContent = `${fit.fitMs.toFixed(2)} ms`;
    this.diagMapMs.textContent = `${mapped.mapMs.toFixed(2)} ms`;
    this.diagSigma.textContent = glrPred.medianNormalizedSigma.toFixed(4);
    this.diagStatus.textContent = this.glr.zeroCopyVideoActive ? 'Tracking (GPUNorm)' : 'Tracking';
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
}

new GnmWebApp();
