import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { OPENXR_EXPRESSION_NAMES, OpenXRIdx } from '../gnm/openxrPostprocess';
import { ARKIT_NAME_TO_OPENXR_INDEX } from '../lib/openxrAvatarDriver';

interface BoneSlot {
  bone: THREE.Object3D;
  restQuat: THREE.Quaternion;
}

interface MorphBinding {
  mesh: THREE.Mesh;
  /** Maps canonical OpenXR index `[0..67]` -> morphTargetInfluences index (or -1). */
  openxrToMorph: Int16Array;
}

const NECK_FRACTIONS: readonly [number, number, number] = [0.2, 0.3, 0.5];

const BONE_PATTERNS: readonly (readonly string[])[] = [
  ['cn_neckbase_jnt', 'neck_base', 'neckbase', 'neck_01', 'neck01'],
  ['cn_neckmid_jnt', 'neck_mid', 'neckmid', 'neck_02', 'neck02', 'neck'],
  ['cn_head_jnt', 'm_head', 'head'],
  ['lf_eye_jnt', 'l_eye', 'eye_l', 'left_eye', 'lefteye', 'eyeball_l', 'l_eyeball'],
  ['rt_eye_jnt', 'r_eye', 'eye_r', 'right_eye', 'righteye', 'eyeball_r', 'r_eyeball'],
];

const IGNORED_BONE_SUFFIXES = ['_end', 'headtop', 'effector'];

function normalizeName(raw: string): string {
  return raw.toLowerCase().replace(/[^a-z0-9]/g, '');
}

const CANONICAL_NORM_TO_IDX = new Map<string, number>(
  OPENXR_EXPRESSION_NAMES.map((name, idx) => [normalizeName(name), idx])
);

// Build L <-> R swap lookup table for selfie mirror mode
const MIRROR_INDEX_MAP = new Int16Array(68);
(() => {
  const byName = new Map(OPENXR_EXPRESSION_NAMES.map((n, i) => [n, i]));
  for (let i = 0; i < 68; i++) {
    const name = OPENXR_EXPRESSION_NAMES[i];
    let swapped = name;
    if (name.endsWith('L')) swapped = name.slice(0, -1) + 'R';
    else if (name.endsWith('R')) swapped = name.slice(0, -1) + 'L';
    else if (name.endsWith('LB')) swapped = name.slice(0, -2) + 'RB';
    else if (name.endsWith('RB')) swapped = name.slice(0, -2) + 'LB';
    else if (name.endsWith('LT')) swapped = name.slice(0, -2) + 'RT';
    else if (name.endsWith('RT')) swapped = name.slice(0, -2) + 'LT';
    else if (name.includes('Left')) swapped = name.replace('Left', 'Right');
    else if (name.includes('Right')) swapped = name.replace('Right', 'Left');
    MIRROR_INDEX_MAP[i] = byName.get(swapped) ?? i;
  }
  // For EyesLookLeftL/RightL: both side (L/R) and direction (Left/Right) flip
  const swapEyeLook = (a: number, b: number) => {
    MIRROR_INDEX_MAP[a] = b;
    MIRROR_INDEX_MAP[b] = a;
  };
  swapEyeLook(OpenXRIdx.EYES_LOOK_LEFT_L, OpenXRIdx.EYES_LOOK_RIGHT_R);
  swapEyeLook(OpenXRIdx.EYES_LOOK_RIGHT_L, OpenXRIdx.EYES_LOOK_LEFT_R);
  swapEyeLook(OpenXRIdx.EYES_LOOK_UP_L, OpenXRIdx.EYES_LOOK_UP_R);
  swapEyeLook(OpenXRIdx.EYES_LOOK_DOWN_L, OpenXRIdx.EYES_LOOK_DOWN_R);
})();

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
  private boneSlots: (BoneSlot | null)[] = [null, null, null, null, null];
  private morphBindings: MorphBinding[] = [];

  // Smooth quaternion interpolation state for jitter-free rendering
  private readonly targetHeadQuat = new THREE.Quaternion();
  private readonly currentHeadQuat = new THREE.Quaternion();
  private readonly targetLeftEyeQuat = new THREE.Quaternion();
  private readonly currentLeftEyeQuat = new THREE.Quaternion();
  private readonly targetRightEyeQuat = new THREE.Quaternion();
  private readonly currentRightEyeQuat = new THREE.Quaternion();

  private readonly tmpAxis = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly currentWeights = new Float32Array(68);
  private readonly targetWeights = new Float32Array(68);
  private smoothingLerp = 0.45;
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
    const hemi = new THREE.HemisphereLight(0xf6f3ee, 0x262c38, 1.15);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight(0xfff4e6, 1.65);
    key.position.set(1.1, 2.2, 2.0);
    this.scene.add(key);

    const fill = new THREE.DirectionalLight(0xc9d9f0, 0.75);
    fill.position.set(-1.6, 1.5, 1.2);
    this.scene.add(fill);

    const rim = new THREE.DirectionalLight(0xffe7c9, 0.85);
    rim.position.set(-0.4, 2.1, -1.8);
    this.scene.add(rim);
  }

  readonly resize = (): void => {
    const parent = this.canvas.parentElement;
    if (!parent) return;
    const w = parent.clientWidth || window.innerWidth;
    const h = parent.clientHeight || window.innerHeight;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer?.setSize(w, h, false);
  };

  /** Loads an official or custom OpenXR `.glb`/`.gltf` avatar URL (or blob URL). */
  async loadAvatar(url: string): Promise<{ matchedMorphs: number; matchedBones: number }> {
    const gltf = await this.loader.loadAsync(url);

    if (this.avatarRoot) {
      this.scene.remove(this.avatarRoot);
      this.disposeObject(this.avatarRoot);
      this.avatarRoot = null;
    }

    const root = gltf.scene;
    this.scene.add(root);
    this.avatarRoot = root;

    // Discover bone slots (neckBase, neckMid, head, leftEye, rightEye)
    this.boneSlots = [null, null, null, null, null];
    const allObjects: THREE.Object3D[] = [];
    root.traverse((obj) => allObjects.push(obj));

    for (let slot = 0; slot < BONE_PATTERNS.length; slot++) {
      const patterns = BONE_PATTERNS[slot];
      let found: THREE.Object3D | null = null;
      for (const pat of patterns) {
        found =
          allObjects.find((o) => {
            const n = o.name.toLowerCase();
            if (!n || IGNORED_BONE_SUFFIXES.some((s) => n.endsWith(s))) return false;
            return n === pat || n.includes(pat);
          }) ?? null;
        if (found) break;
      }
      if (found) {
        this.boneSlots[slot] = { bone: found, restQuat: found.quaternion.clone() };
      }
    }

    // Discover morph target bindings on all skinned/morphed meshes
    this.morphBindings = [];
    let maxMatchedMorphs = 0;
    root.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh) return;
      mesh.frustumCulled = false;

      if (mesh.morphTargetDictionary && mesh.morphTargetInfluences) {
        const map = new Int16Array(68).fill(-1);
        let matched = 0;
        for (const [rawName, morphIdx] of Object.entries(mesh.morphTargetDictionary)) {
          const norm = normalizeName(rawName);
          const oxrIdx = CANONICAL_NORM_TO_IDX.get(norm) ?? ARKIT_NAME_TO_OPENXR_INDEX[norm];
          if (oxrIdx !== undefined && map[oxrIdx] === -1) {
            map[oxrIdx] = morphIdx;
            matched++;
          } else if (norm === 'tonguetipalveolar' && map[OpenXRIdx.TONGUE_UP] === -1) {
            map[OpenXRIdx.TONGUE_UP] = morphIdx;
          } else if (norm === 'tonguetipinterdental' && map[OpenXRIdx.TONGUE_DOWN] === -1) {
            map[OpenXRIdx.TONGUE_DOWN] = morphIdx;
          }
        }
        if (matched > 0) {
          this.morphBindings.push({ mesh, openxrToMorph: map });
          if (matched > maxMatchedMorphs) maxMatchedMorphs = matched;
        }
      }
    });

    // Auto-frame portrait camera on head/eye height
    this.frameAvatar(root, gltf.userData);

    const matchedBones = this.boneSlots.filter((b) => b !== null).length;
    return { matchedMorphs: maxMatchedMorphs, matchedBones };
  }

  private frameAvatar(root: THREE.Object3D, extras: Record<string, unknown> | undefined): void {
    const box = new THREE.Box3().setFromObject(root);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());

    let targetY = center.y;
    if (typeof extras?.gnm_target_z === 'number' && Number.isFinite(extras.gnm_target_z)) {
      targetY = extras.gnm_target_z;
    } else if (this.boneSlots[3] && this.boneSlots[4]) {
      const pL = new THREE.Vector3();
      const pR = new THREE.Vector3();
      this.boneSlots[3].bone.getWorldPosition(pL);
      this.boneSlots[4].bone.getWorldPosition(pR);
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
    const { openxrWeights, headRotVec, leftEyeRotVec, rightEyeRotVec, mirror } = input;

    const hasEyeBones = this.boneSlots[3] !== null && this.boneSlots[4] !== null;
    for (let i = 0; i < 68; i++) {
      if (
        hasEyeBones &&
        i >= OpenXRIdx.EYES_LOOK_DOWN_L &&
        i <= OpenXRIdx.EYES_LOOK_UP_R
      ) {
        this.targetWeights[i] = 0;
        continue;
      }
      const srcIdx = mirror ? MIRROR_INDEX_MAP[i] : i;
      const w = openxrWeights[srcIdx] ?? 0;
      this.targetWeights[i] = w < 0 ? 0 : w > 1 ? 1 : w;
    }

    // Head rotation: mirror negates yaw (Y) and roll (Z)
    const hx = headRotVec[0];
    const hy = mirror ? -headRotVec[1] : headRotVec[1];
    const hz = mirror ? -headRotVec[2] : headRotVec[2];
    this.setQuatFromAxisAngleVec(hx, hy, hz, this.targetHeadQuat);

    // Eye gaze: mirror swaps left/right eyes and negates yaw (Y)
    const lSrc = mirror ? rightEyeRotVec : leftEyeRotVec;
    const rSrc = mirror ? leftEyeRotVec : rightEyeRotVec;
    this.setQuatFromAxisAngleVec(lSrc[0], mirror ? -lSrc[1] : lSrc[1], 0, this.targetLeftEyeQuat);
    this.setQuatFromAxisAngleVec(rSrc[0], mirror ? -rSrc[1] : rSrc[1], 0, this.targetRightEyeQuat);

    if (immediate) {
      this.currentWeights.set(this.targetWeights);
      this.currentHeadQuat.copy(this.targetHeadQuat);
      this.currentLeftEyeQuat.copy(this.targetLeftEyeQuat);
      this.currentRightEyeQuat.copy(this.targetRightEyeQuat);
      this.applyCurrentPoseToRig();
    }
  }

  setRenderSmoothing(alpha: number): void {
    // Higher alpha -> smoother visual interpolation between inference frames
    this.smoothingLerp = Math.max(0.18, Math.min(0.85, 1 - alpha * 0.72));
  }

  private setQuatFromAxisAngleVec(rx: number, ry: number, rz: number, out: THREE.Quaternion): void {
    const angle = Math.hypot(rx, ry, rz);
    if (angle < 1e-6) {
      out.identity();
      return;
    }
    this.tmpAxis.set(rx / angle, ry / angle, rz / angle);
    out.setFromAxisAngle(this.tmpAxis, angle);
  }

  private applyCurrentPoseToRig(): void {
    // 1. Apply 68 OpenXR blendshapes
    for (let b = 0; b < this.morphBindings.length; b++) {
      const { mesh, openxrToMorph } = this.morphBindings[b];
      const influences = mesh.morphTargetInfluences;
      if (!influences) continue;
      for (let i = 0; i < 68; i++) {
        const mIdx = openxrToMorph[i];
        if (mIdx >= 0 && mIdx < influences.length) {
          influences[mIdx] = this.currentWeights[i];
        }
      }
    }

    // 2. Apply hierarchical neck/head split (20% / 30% / 50% matching Google openxr_avatar.py)
    const q = this.currentHeadQuat;
    const wClamped = Math.max(-1, Math.min(1, q.w));
    const totalAngle = 2 * Math.acos(wClamped);
    const sinHalf = Math.sqrt(Math.max(0, 1 - wClamped * wClamped));
    if (sinHalf > 1e-5 && totalAngle > 1e-5) {
      this.tmpAxis.set(q.x / sinHalf, q.y / sinHalf, q.z / sinHalf);
    } else {
      this.tmpAxis.set(0, 1, 0);
    }

    for (let slot = 0; slot < 3; slot++) {
      const entry = this.boneSlots[slot];
      if (!entry) continue;
      // If neck bones are absent on a custom avatar, give full rotation to head bone
      const frac =
        slot === 2 && !this.boneSlots[0] && !this.boneSlots[1] ? 1.0 : NECK_FRACTIONS[slot];
      this.tmpQuat.setFromAxisAngle(this.tmpAxis, totalAngle * frac);
      entry.bone.quaternion.copy(entry.restQuat).multiply(this.tmpQuat);
    }

    // 3. Apply left & right eye gaze rotations
    if (this.boneSlots[3]) {
      this.boneSlots[3].bone.quaternion
        .copy(this.boneSlots[3].restQuat)
        .multiply(this.currentLeftEyeQuat);
    }
    if (this.boneSlots[4]) {
      this.boneSlots[4].bone.quaternion
        .copy(this.boneSlots[4].restQuat)
        .multiply(this.currentRightEyeQuat);
    }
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
      // Framerate-independent exponential smoothing referenced to a 30 Hz baseline
      const t = 1 - Math.pow(1 - this.smoothingLerp, dtSec * 30);
      const tEye = Math.min(1, 1 - Math.pow(1 - Math.min(0.95, this.smoothingLerp * 1.25), dtSec * 30));

      for (let i = 0; i < 68; i++) {
        this.currentWeights[i] += (this.targetWeights[i] - this.currentWeights[i]) * t;
      }
      this.currentHeadQuat.slerp(this.targetHeadQuat, t);
      this.currentLeftEyeQuat.slerp(this.targetLeftEyeQuat, tEye);
      this.currentRightEyeQuat.slerp(this.targetRightEyeQuat, tEye);

      this.applyCurrentPoseToRig();
      this.controls.update();
      this.renderer?.render(this.scene, this.camera);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private disposeObject(obj: THREE.Object3D): void {
    obj.traverse((child) => {
      const mesh = child as THREE.Mesh;
      if (mesh.isMesh) {
        mesh.geometry?.dispose();
        const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        for (const m of mats) m?.dispose();
      }
    });
  }

  dispose(): void {
    cancelAnimationFrame(this.rafId);
    window.removeEventListener('resize', this.resize);
    this.controls.dispose();
    this.renderer?.dispose();
  }
}
