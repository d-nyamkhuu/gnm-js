import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { OpenXRAvatarDriver } from '../lib/openxrAvatarDriver';

export interface AvatarPoseInput {
  openxrWeights: Float32Array;
  /** Head rotation axis-angle `[rx, ry, rz]` in Y-up space. */
  headRotVec: Float32Array;
  /** Left eye rotation axis-angle `[rx, ry, rz]` in Y-up space. */
  leftEyeRotVec: Float32Array;
  /** Right eye rotation axis-angle `[rx, ry, rz]` in Y-up space. */
  rightEyeRotVec: Float32Array;
  /** If true, mirrors horizontal yaw, roll, eye gaze, and L/R blendshapes. */
  mirror: boolean;
}

interface AvatarRenderer {
  readonly domElement: HTMLCanvasElement;
  toneMapping: THREE.ToneMapping;
  toneMappingExposure: number;
  outputColorSpace: string;
  setPixelRatio(value: number): void;
  setSize(width: number, height: number, updateStyle?: boolean): void;
  render(scene: THREE.Scene, camera: THREE.Camera): void;
  dispose(): void;
}

/**
 * Three.js Studio Viewport and real-time OpenXR rigged `.glb` avatar controller.
 * Uses native `WebGPURenderer` when WebGPU is available (eliminating WebGL/ANGLE completely
 * on iOS Safari and sharing a single Metal GPUDevice with Pure WGSL inference), with
 * automatic `WebGLRenderer` fallback on non-WebGPU browsers.
 */
export class OpenXRAvatarScene {
  private readonly canvas: HTMLCanvasElement;
  private renderer: AvatarRenderer | null = null;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly loader = new GLTFLoader();

  public rendererBackend: 'WebGPU' | 'WebGL2' = 'WebGL2';
  private sharedGpuDevice: GPUDevice | null = null;

  private avatarRoot: THREE.Object3D | null = null;
  private driver: OpenXRAvatarDriver | null = null;
  private loadRequest = 0;
  private disposed = false;
  private smoothing = 0.35;
  // Tracking buffers are reused. Keep a snapshot for switches while paused.
  private readonly pose = {
    valid: true,
    openxrWeights: new Float32Array(68),
    headRotVec: new Float32Array(3),
    leftEyeRotVec: new Float32Array(3),
    rightEyeRotVec: new Float32Array(3),
    mirror: false,
  };
  private rafId = 0;
  private readonly isMobile: boolean;
  private readonly isIos: boolean;
  private trackingActive = false;
  private targetRenderFps: 30 | 60 = 60;
  private isOrbiting = false;
  private lastRenderMs = 0;
  private initialized = false;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.isIos =
      /iPhone|iPad|iPod/i.test(navigator.userAgent) ||
      (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
    this.isMobile = this.isIos || /Android/i.test(navigator.userAgent);
    this.targetRenderFps = this.isMobile ? 30 : 60;
    this.scene = new THREE.Scene();

    this.camera = new THREE.PerspectiveCamera(28, 1, 0.05, 25);
    this.camera.position.set(0, 1.5, 0.88);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.enablePan = false;
    this.controls.minDistance = 0.42;
    this.controls.maxDistance = 2.0;
    this.controls.minPolarAngle = Math.PI * 0.25;
    this.controls.maxPolarAngle = Math.PI * 0.72;
    this.controls.target.set(0, 1.48, 0);
    this.controls.addEventListener('start', () => {
      this.isOrbiting = true;
    });
    this.controls.addEventListener('end', () => {
      this.isOrbiting = false;
    });

    this.setupStudioLighting();
    window.addEventListener('resize', this.resize);
  }

  get gpuDevice(): GPUDevice | null {
    return this.sharedGpuDevice;
  }

  /**
   * Initializes the optimal Three.js renderer for each platform:
   * - Windows / macOS / Linux / Android: battle-tested `WebGLRenderer` (fast 68-morph-target
   *   shader, zero dual-GPUDevice contention with Pure WGSL compute).
   * - iOS Safari: native `WebGPURenderer` sharing a single Metal `GPUDevice` with Pure WGSL
   *   inference (avoids Safari's WebGL/ANGLE-vs-WebGPU context contention).
   */
  async init(): Promise<GPUDevice | null> {
    if (this.initialized) return this.sharedGpuDevice;
    this.initialized = true;

    const params = new URLSearchParams(window.location.search);
    const rendererParam = params.get('renderer');
    const forceWebgl = rendererParam === 'webgl';
    const forceWebgpu = rendererParam === 'webgpu';
    const preferWebGpuRenderer = (this.isIos && !forceWebgl) || forceWebgpu;
    const gpu =
      typeof navigator !== 'undefined' ? (navigator as Navigator & { gpu?: GPU }).gpu : undefined;

    let hasUsableWebGpu = false;
    if (preferWebGpuRenderer && gpu) {
      try {
        const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
        hasUsableWebGpu = Boolean(adapter);
      } catch {
        hasUsableWebGpu = false;
      }
    }

    if (hasUsableWebGpu) {
      try {
        const { WebGPURenderer } = await import('three/webgpu');
        const gpuRenderer = new WebGPURenderer({
          canvas: this.canvas,
          antialias: !this.isMobile,
          alpha: true,
          powerPreference: 'high-performance',
        });
        await gpuRenderer.init();
        const backend = gpuRenderer.backend as unknown as {
          isWebGPUBackend?: boolean;
          device?: GPUDevice;
        };
        if (backend?.isWebGPUBackend && backend.device) {
          this.renderer = gpuRenderer as unknown as AvatarRenderer;
          this.sharedGpuDevice = backend.device;
          this.rendererBackend = 'WebGPU';
        } else {
          gpuRenderer.dispose();
        }
      } catch (err) {
        console.warn('[Avatar] WebGPURenderer init failed, falling back to WebGL2:', err);
      }
    }

    let activeRenderer = this.renderer;
    if (!activeRenderer) {
      activeRenderer = new THREE.WebGLRenderer({
        canvas: this.canvas,
        antialias: !this.isMobile,
        alpha: true,
        powerPreference: 'high-performance',
      });
      this.renderer = activeRenderer;
      this.rendererBackend = 'WebGL2';
    }

    // Cap pixel ratio at 1.5x on desktop (avoids 4K/5K Retina fill-rate burn) and 1.25x on mobile
    activeRenderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, this.isMobile ? 1.25 : 1.5));
    activeRenderer.toneMapping = THREE.ACESFilmicToneMapping;
    activeRenderer.toneMappingExposure = 1.08;
    activeRenderer.outputColorSpace = THREE.SRGBColorSpace;
    this.resize();
    this.startRenderLoop();
    return this.sharedGpuDevice;
  }

  setTrackingActive(active: boolean): void {
    this.trackingActive = active;
  }

  setTargetRenderFps(fps: 30 | 60): void {
    this.targetRenderFps = fps;
  }

  private setupStudioLighting(): void {
    const hemi = new THREE.HemisphereLight(0xfff6f1, 0xebd8ff, 1.42);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight(0xfff1e4, 2.05);
    key.position.set(1.1, 2.2, 2.0);
    this.scene.add(key);

    const fill = new THREE.DirectionalLight(0xd4e6ff, 0.95);
    fill.position.set(-1.6, 0.15, 1.2);
    this.scene.add(fill);

    const rim = new THREE.DirectionalLight(0xffe7dc, 2.15);
    rim.position.set(-1.1, 1.7, -1.4);
    this.scene.add(rim);
  }

  readonly resize = (): void => {
    const parent = this.canvas.parentElement;
    if (!parent) return;
    const w = parent.clientWidth || window.innerWidth;
    const h = parent.clientHeight || window.innerHeight;
    this.camera.aspect = w / h;
    // Keep cheeks and ears in frame on tall phones without resetting orbit.
    this.camera.zoom = Math.min(1, this.camera.aspect / 0.69);
    this.camera.updateProjectionMatrix();
    this.renderer?.setSize(w, h, false);
  };

  /**
   * Loads an official or custom OpenXR `.glb`/`.gltf` avatar URL (or blob URL).
   * The latest call wins: an earlier one that finishes later is discarded and resolves with
   * `superseded: true`.
   */
  async loadAvatar(
    url: string
  ): Promise<{ matchedMorphs: number; matchedBones: number; superseded?: boolean }> {
    const request = ++this.loadRequest;
    const gltf = await this.loader.loadAsync(url);
    if (request !== this.loadRequest || this.disposed) {
      this.disposeObject(gltf.scene);
      return { matchedMorphs: 0, matchedBones: 0, superseded: true };
    }

    if (this.avatarRoot) {
      this.scene.remove(this.avatarRoot);
      this.disposeObject(this.avatarRoot);
      this.avatarRoot = null;
    }

    const root = gltf.scene;
    this.scene.add(root);
    this.avatarRoot = root;

    this.driver = new OpenXRAvatarDriver(root, {
      mirror: this.pose.mirror,
      smoothing: this.smoothing,
    });
    this.frameAvatar(root, root.userData);
    this.driver.applyFrame(this.pose, true);
    const { matchedMorphs, matchedBones } = this.driver.stats;
    return { matchedMorphs, matchedBones };
  }

  private frameAvatar(root: THREE.Object3D, extras: Record<string, unknown> | undefined): void {
    const box = new THREE.Box3().setFromObject(root);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());

    const eyes = this.driver?.eyePositions();
    let targetY = center.y;
    if (typeof extras?.gnm_target_z === 'number' && Number.isFinite(extras.gnm_target_z)) {
      targetY = extras.gnm_target_z;
      // Center the authored portrait independently of asymmetric accessories.
      center.x = 0;
      center.z = 0;
    } else if (eyes) {
      const [pL, pR] = eyes;
      targetY = 0.5 * (pL.y + pR.y) - 0.015;
    } else if (size.y > 0.6) {
      targetY = box.max.y - 0.16;
    }

    const headSpan = Math.min(size.y, 0.48);
    const dist = Math.max(0.68, headSpan * 2.05);
    this.controls.target.set(center.x, targetY - 0.01, center.z);
    this.camera.position.set(center.x, targetY + 0.01, center.z + dist);
    this.controls.update();
  }

  /** Updates the avatar's target OpenXR blendshapes, head/neck pose, and eye gaze. */
  setPose(input: AvatarPoseInput, immediate = false): void {
    if (input.openxrWeights.length === 68) {
      this.pose.openxrWeights.set(input.openxrWeights);
    } else {
      this.pose.openxrWeights.fill(0);
      this.pose.openxrWeights.set(input.openxrWeights.subarray(0, 68));
    }
    this.pose.headRotVec.set(input.headRotVec);
    this.pose.leftEyeRotVec.set(input.leftEyeRotVec);
    this.pose.rightEyeRotVec.set(input.rightEyeRotVec);
    this.pose.mirror = input.mirror;
    this.driver?.setMirror(input.mirror);
    this.driver?.applyFrame(this.pose, immediate);
  }

  setRenderSmoothing(alpha: number): void {
    this.smoothing = alpha;
    this.driver?.setSmoothing(alpha);
  }

  private startRenderLoop(): void {
    const tick = (now: number) => {
      this.rafId = requestAnimationFrame(tick);
      // Pace 3D renders to targetRenderFps during active tracking (60 Hz on desktop & mobile Turbo,
      // 30 Hz on mobile GNM HQ) so 120-240 Hz displays don't waste GPU cycles between camera frames.
      const minFrameGapMs = this.targetRenderFps >= 60 ? 15.5 : 31;
      if (this.trackingActive && !this.isOrbiting && now - this.lastRenderMs < minFrameGapMs) {
        return;
      }
      const prevMs = this.lastRenderMs || now - 33.33;
      this.lastRenderMs = now;
      const dtSec = Math.min(0.06, Math.max(0.001, (now - prevMs) / 1000));
      this.driver?.update(dtSec);
      this.controls.update();
      this.renderer?.render(this.scene, this.camera);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private disposeObject(obj: THREE.Object3D): void {
    obj.traverse((child) => {
      const mesh = child as THREE.SkinnedMesh;
      if (!mesh.isMesh) return;
      mesh.geometry?.dispose();
      mesh.skeleton?.dispose();
      for (const material of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
        if (!material) continue;
        // Disposing a material leaves its textures and their decoded images alive.
        for (const value of Object.values(material)) {
          const texture = value as THREE.Texture | null;
          if (!texture?.isTexture) continue;
          texture.dispose();
          if (typeof ImageBitmap !== 'undefined' && texture.image instanceof ImageBitmap) {
            texture.image.close();
          }
        }
        material.dispose();
      }
    });
  }

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.rafId);
    if (this.avatarRoot) this.disposeObject(this.avatarRoot);
    this.avatarRoot = null;
    this.driver = null;
    window.removeEventListener('resize', this.resize);
    this.controls.dispose();
    this.renderer?.dispose();
  }
}
