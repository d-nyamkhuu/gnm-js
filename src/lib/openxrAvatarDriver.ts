import * as THREE from 'three';
import { OPENXR_EXPRESSION_NAMES, OpenXRIdx } from '../gnm/openxrPostprocess';
import type { TrackingFrame } from './gnmTracker';

export interface AvatarBoneOverrides {
  neckBase?: string | THREE.Object3D;
  neckMid?: string | THREE.Object3D;
  head?: string | THREE.Object3D;
  leftEye?: string | THREE.Object3D;
  rightEye?: string | THREE.Object3D;
}

export interface AvatarDriverOptions {
  /** Mirror horizontal yaw, roll, eye gaze, and L/R blendshapes for selfie cameras (default `true`). */
  mirror?: boolean;
  /** Smoothing factor `[0..0.9]` applied inside `update(dtSec)` (default `0.35`). */
  smoothing?: number;
  /**
   * Automatically map standard Apple ARKit / Ready Player Me / Blender Faceit 52 morph target
   * names (e.g. `jawOpen`, `mouthSmileLeft`, `eyeBlinkLeft`, `tongueOut`) in addition to
   * canonical 68 Khronos OpenXR morph target names (default `true`).
   */
  arkitAutoMap?: boolean;
  /** Optional custom bone name or direct `THREE.Object3D` overrides for non-standard rigs. */
  bones?: AvatarBoneOverrides;
  /**
   * Optional custom morph-target mapping from your character's morph name to a canonical
   * OpenXR expression name (e.g. `{ 'Smile_L': 'LipCornerPullerL', 'MouthOpen': 'JawDrop' }`)
   * or index `[0..67]`.
   */
  blendshapeMap?: Record<string, string | number>;
  /**
   * Custom neck/head split fractions `[neckBase, neckMid, head]` (default `[0.2, 0.3, 0.5]`).
   * The share of a joint the rig does not have is spread over the ones it does.
   */
  neckFractions?: readonly [number, number, number];
}

export interface AvatarBindStats {
  matchedMorphs: number;
  matchedMeshes: number;
  matchedBones: number;
  hasEyeBones: boolean;
}

interface BoneSlot {
  bone: THREE.Object3D;
  restQuat: THREE.Quaternion;
  /** Rest orientation of the bone's parent relative to the avatar root, and its inverse. */
  parentRest: THREE.Quaternion;
  parentRestInv: THREE.Quaternion;
}

interface MorphBinding {
  mesh: THREE.Mesh;
  /** Maps canonical OpenXR index `[0..67]` -> list of morphTargetInfluences indices on this mesh. */
  openxrToMorphs: Int16Array;
}

function normalizeName(raw: string): string {
  return raw.toLowerCase().replace(/[^a-z0-9]/g, '');
}

const CANONICAL_NORM_TO_IDX = new Map<string, number>(
  OPENXR_EXPRESSION_NAMES.map((name, idx) => [normalizeName(name), idx])
);

/**
 * Maps normalized Apple ARKit / Ready Player Me / Blender Faceit morph target names
 * onto canonical 68 Khronos OpenXR indices so almost any web `.glb` avatar works out of the box!
 */
export const ARKIT_NAME_TO_OPENXR_INDEX: Readonly<Record<string, number>> = {
  browdownleft: 0,
  browdownright: 1,
  cheekpuff: 2,
  cheeksquintleft: 4,
  cheeksquintright: 5,
  mouthshruglower: 8,
  mouthshrugupper: 9,
  mouthdimpleleft: 10,
  mouthdimpleright: 11,
  eyeblinkleft: 12,
  eyeblinkright: 13,
  eyelookdownleft: 14,
  eyelookdownright: 15,
  eyelookoutleft: 16,
  eyelookinright: 17,
  eyelookinleft: 18,
  eyelookoutright: 19,
  eyelookupleft: 20,
  eyelookupright: 21,
  browinnerup: 22,
  jawopen: 24,
  jawleft: 25,
  jawright: 26,
  jawforward: 27,
  eyesquintleft: 28,
  eyesquintright: 29,
  mouthfrownleft: 30,
  mouthfrownright: 31,
  mouthsmileleft: 32,
  mouthsmileright: 33,
  mouthfunnel: 34,
  mouthpressleft: 38,
  mouthpressright: 39,
  mouthpucker: 40,
  mouthstretchleft: 42,
  mouthstretchright: 43,
  mouthrolllower: 44,
  mouthrollupper: 45,
  mouthclose: 50,
  mouthlowerdownleft: 51,
  mouthlowerdownright: 52,
  mouthleft: 53,
  mouthright: 54,
  nosesneerleft: 55,
  nosesneerright: 56,
  browouterupleft: 57,
  browouterupright: 58,
  eyewideleft: 59,
  eyewideright: 60,
  mouthupperupleft: 61,
  mouthupperupright: 62,
  tongueout: 63,
};

/** Words that mark helper joints next to a real head, neck or eye bone. */
const HELPER_TOKENS = new Set([
  'end', 'top', 'tip', 'nub', 'effector', 'ik', 'pole', 'target', 'ctrl', 'control', 'socket',
  'brow', 'lid', 'lash', 'upper', 'lower', 'inner', 'outer', 'corner', 'master', 'roll',
]);
const LEFT_TOKENS = new Set(['l', 'lf', 'lt', 'left']);
const RIGHT_TOKENS = new Set(['r', 'rt', 'right']);

/** `mixamorig:LeftEye`, `CC_Base_L_Eye`, `eyeball_l` -> lowercase words without digits. */
function nameTokens(name: string): string[] {
  return name
    .replace(/mixamorig\d*:?/i, '')
    .replace(/([a-z])([A-Z])/g, '$1 $2')
    .toLowerCase()
    .replace(/(left|right)(?=eye)/g, '$1 ')
    .split(/[^a-z]+/)
    .filter(Boolean);
}

function depthOf(obj: THREE.Object3D): number {
  let depth = 0;
  for (let p = obj.parent; p; p = p.parent) depth++;
  return depth;
}

/**
 * Finds `[neckBase, neckMid, head, leftEye, rightEye]` by whole words in the joint names, so
 * `LeftEyebrow` is not an eye and a `Wolf3D_Head` mesh is not the head joint.
 */
function discoverBones(objects: THREE.Object3D[]): (THREE.Object3D | null)[] {
  // Prefer skeleton joints, then plain groups. Unskinned rigs may only have rigid meshes.
  const bones = objects.filter((o) => (o as THREE.Bone).isBone);
  const groups = objects.filter((o) => !(o as THREE.Mesh).isMesh);
  const named = (pool: THREE.Object3D[]) =>
    pool
      .map((obj) => ({ obj, tokens: nameTokens(obj.name) }))
      .filter(({ tokens }) => !tokens.some((t) => HELPER_TOKENS.has(t)));
  const pools = (bones.length > 0 ? [bones] : [groups, objects]).map(named);
  type Candidate = ReturnType<typeof named>[number];

  const search = (match: (tokens: string[]) => boolean): Candidate[] => {
    for (const pool of pools) {
      const found = pool.filter(({ tokens }) => match(tokens));
      // The plainest name wins, then the joint closest to the root.
      found.sort((a, b) => a.tokens.length - b.tokens.length || depthOf(a.obj) - depthOf(b.obj));
      if (found.length > 0) return found;
    }
    return [];
  };
  const isEye = (tokens: string[]) => tokens.includes('eye') || tokens.includes('eyeball');
  const has = (tokens: string[], side: Set<string>) => tokens.some((t) => side.has(t));

  const head = search((t) => t.includes('head'))[0]?.obj ?? null;
  const leftEye = search((t) => isEye(t) && has(t, LEFT_TOKENS))[0]?.obj ?? null;
  const rightEye = search((t) => isEye(t) && has(t, RIGHT_TOKENS))[0]?.obj ?? null;

  const necks = search((t) => t.some((w) => w.startsWith('neck')))
    .map(({ obj }) => obj)
    .sort((a, b) => depthOf(a) - depthOf(b));
  const neckBase = necks.length > 1 ? necks[0] : null;
  const neckMid = necks.length > 1 ? necks[1] : (necks[0] ?? null);
  return [neckBase, neckMid, head, leftEye, rightEye];
}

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
  const swapEyeLook = (a: number, b: number) => {
    MIRROR_INDEX_MAP[a] = b;
    MIRROR_INDEX_MAP[b] = a;
  };
  swapEyeLook(OpenXRIdx.EYES_LOOK_LEFT_L, OpenXRIdx.EYES_LOOK_RIGHT_R);
  swapEyeLook(OpenXRIdx.EYES_LOOK_RIGHT_L, OpenXRIdx.EYES_LOOK_LEFT_R);
  swapEyeLook(OpenXRIdx.EYES_LOOK_UP_L, OpenXRIdx.EYES_LOOK_UP_R);
  swapEyeLook(OpenXRIdx.EYES_LOOK_DOWN_L, OpenXRIdx.EYES_LOOK_DOWN_R);
})();

/** Swaps left and right channels, as `OpenXRAvatarDriver` does for selfie cameras. */
export function mirrorOpenXrWeights(weights: Float32Array): Float32Array {
  return Float32Array.from(MIRROR_INDEX_MAP, (source) => weights[source] ?? 0);
}

/**
 * Reusable Three.js character driver that binds ANY rigged `THREE.Object3D`
 * (Khronos OpenXR 68, Apple ARKit 52 / Ready Player Me / Blender, or custom-named rigs)
 * directly to `GnmTracker` output frames inside your own Three.js scene.
 */
export class OpenXRAvatarDriver {
  private readonly root: THREE.Object3D;
  private readonly boneSlots: (BoneSlot | null)[] = [null, null, null, null, null];
  private readonly morphBindings: MorphBinding[] = [];
  private readonly neckFractions: readonly number[];

  private readonly lidFollow: boolean;
  private readonly lipSeal: boolean;
  private mirror: boolean;
  private smoothingLerp: number;

  private readonly targetWeights = new Float32Array(68);
  private readonly currentWeights = new Float32Array(68);
  private readonly targetHeadQuat = new THREE.Quaternion();
  private readonly currentHeadQuat = new THREE.Quaternion();
  private readonly targetLeftEyeQuat = new THREE.Quaternion();
  private readonly currentLeftEyeQuat = new THREE.Quaternion();
  private readonly targetRightEyeQuat = new THREE.Quaternion();
  private readonly currentRightEyeQuat = new THREE.Quaternion();
  private readonly tmpAxis = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();

  public readonly stats: AvatarBindStats;

  constructor(avatarRoot: THREE.Object3D, options: AvatarDriverOptions = {}) {
    this.root = avatarRoot;
    // The bundled avatars use gaze morphs for lids only. Other rigs may
    // rotate the eyeball itself with these morphs, duplicating joint motion.
    this.lidFollow = avatarRoot.userData.gnm_lid_follow === true;
    this.lipSeal = avatarRoot.userData.gnm_lip_seal === true;
    this.mirror = options.mirror ?? true;
    const alpha = options.smoothing ?? 0.35;
    this.smoothingLerp = Math.max(0.18, Math.min(0.9, 1 - alpha * 0.72));

    const allObjects: THREE.Object3D[] = [];
    this.root.traverse((obj) => allObjects.push(obj));

    // 1. Bind skeleton joints (user overrides -> auto-discovery)
    const overrideSlots: Array<string | THREE.Object3D | undefined> = [
      options.bones?.neckBase,
      options.bones?.neckMid,
      options.bones?.head,
      options.bones?.leftEye,
      options.bones?.rightEye,
    ];

    const discovered = discoverBones(allObjects);
    for (let slot = 0; slot < 5; slot++) {
      let found: THREE.Object3D | null = null;
      const ov = overrideSlots[slot];
      if (ov instanceof THREE.Object3D) {
        found = ov;
      } else if (typeof ov === 'string') {
        const targetNorm = normalizeName(ov);
        found =
          allObjects.find((o) => o.name === ov || normalizeName(o.name) === targetNorm) ?? null;
      } else {
        found = discovered[slot];
      }
      if (found) this.boneSlots[slot] = this.makeSlot(found);
    }

    const fractions = options.neckFractions ?? [0.2, 0.3, 0.5];
    const total = fractions[0] + fractions[1] + fractions[2];
    const present = fractions.reduce((sum, f, slot) => sum + (this.boneSlots[slot] ? f : 0), 0);
    this.neckFractions = fractions.map((f) => (present > 0 ? (f * total) / present : 0));

    // 2. Build custom blendshape lookup table
    const customNormMap = new Map<string, number>();
    if (options.blendshapeMap) {
      for (const [rawMorph, target] of Object.entries(options.blendshapeMap)) {
        const idx =
          typeof target === 'number'
            ? target
            : CANONICAL_NORM_TO_IDX.get(normalizeName(target));
        if (idx !== undefined && idx >= 0 && idx < 68) {
          customNormMap.set(normalizeName(rawMorph), idx);
        }
      }
    }

    const useArkit = options.arkitAutoMap ?? true;
    let maxMatched = 0;

    this.root.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh || !mesh.morphTargetDictionary || !mesh.morphTargetInfluences) return;
      mesh.frustumCulled = false;

      const map = new Int16Array(68).fill(-1);
      let matched = 0;

      for (const [rawName, morphIdx] of Object.entries(mesh.morphTargetDictionary)) {
        const norm = normalizeName(rawName);
        let oxrIdx = customNormMap.get(norm) ?? CANONICAL_NORM_TO_IDX.get(norm);
        if (oxrIdx === undefined && useArkit) {
          oxrIdx = ARKIT_NAME_TO_OPENXR_INDEX[norm];
        }
        if (oxrIdx === undefined) {
          if (norm === 'tonguetipalveolar') oxrIdx = OpenXRIdx.TONGUE_UP;
          else if (norm === 'tonguetipinterdental') oxrIdx = OpenXRIdx.TONGUE_DOWN;
        }
        if (oxrIdx !== undefined && map[oxrIdx] === -1) {
          map[oxrIdx] = morphIdx;
          matched++;
        }
      }

      if (matched > 0) {
        this.morphBindings.push({ mesh, openxrToMorphs: map });
        if (matched > maxMatched) maxMatched = matched;
      }
    });

    this.stats = {
      matchedMorphs: maxMatched,
      matchedMeshes: this.morphBindings.length,
      matchedBones: this.boneSlots.filter(Boolean).length,
      hasEyeBones: Boolean(this.boneSlots[3] && this.boneSlots[4]),
    };
  }

  private makeSlot(bone: THREE.Object3D): BoneSlot {
    const parentRest = new THREE.Quaternion();
    for (let p = bone.parent; p && p !== this.root; p = p.parent) parentRest.premultiply(p.quaternion);
    return {
      bone,
      restQuat: bone.quaternion.clone(),
      parentRest,
      parentRestInv: parentRest.clone().invert(),
    };
  }

  /**
   * Turns a joint from its rest pose by a rotation given in the avatar's own axes (Y up, facing
   * +Z), whichever way the joint's local axes point.
   */
  private rotateFromRest(slot: BoneSlot, rotation: THREE.Quaternion): void {
    slot.bone.quaternion
      .copy(slot.parentRestInv)
      .multiply(rotation)
      .multiply(slot.parentRest)
      .multiply(slot.restQuat);
  }

  eyePositions(): [THREE.Vector3, THREE.Vector3] | null {
    const [, , , left, right] = this.boneSlots;
    if (!left || !right) return null;
    return [left.bone.getWorldPosition(new THREE.Vector3()), right.bone.getWorldPosition(new THREE.Vector3())];
  }

  setMirror(mirror: boolean): void {
    this.mirror = mirror;
  }

  setSmoothing(alpha: number): void {
    this.smoothingLerp = Math.max(0.18, Math.min(0.9, 1 - alpha * 0.72));
  }

  /**
   * Feeds a `TrackingFrame` from `GnmTracker` into this character.
   * Call `update(dtSec)` inside your Three.js render loop for smooth interpolation,
   * or pass `immediate = true` to apply synchronously right away.
   */
  applyFrame(
    frame: Pick<
      TrackingFrame,
      'valid' | 'openxrWeights' | 'headRotVec' | 'leftEyeRotVec' | 'rightEyeRotVec'
    >,
    immediate = false
  ): void {
    if (!frame.valid) return;
    const { openxrWeights, headRotVec, leftEyeRotVec, rightEyeRotVec } = frame;
    const mirror = this.mirror;
    for (let i = 0; i < 68; i++) {
      const w = openxrWeights[mirror ? MIRROR_INDEX_MAP[i] : i] ?? 0;
      this.targetWeights[i] = Number.isFinite(w) ? Math.max(0, Math.min(1, w)) : 0;
    }

    if (this.lipSeal) {
      // Keep closed-mouth speech poses closed. The mapper can predict jaw
      // motion alongside lip contact. Only resolve this on the bundled rigs,
      // whose jaw target also separates the lips.
      const w = this.targetWeights;
      const press = Math.min(w[OpenXRIdx.LIP_PRESSOR_L], w[OpenXRIdx.LIP_PRESSOR_R]);
      const contact = Math.max(w[OpenXRIdx.LIPS_TOWARD], press) * (1 - w[OpenXRIdx.TONGUE_OUT]);
      w[OpenXRIdx.JAW_DROP] *= 1 - contact;
      for (let i = OpenXRIdx.LIP_FUNNELER_LB; i <= OpenXRIdx.LIP_FUNNELER_RT; i++) {
        w[i] *= 1 - contact;
      }
      for (let side = 0; side < 2; side++) {
        w[OpenXRIdx.LOWER_LIP_DEPRESSOR_L + side] *= 1 - contact;
        w[OpenXRIdx.UPPER_LIP_RAISER_L + side] *= 1 - contact;
      }
    }

    const hx = headRotVec[0];
    const hy = mirror ? -headRotVec[1] : headRotVec[1];
    const hz = mirror ? -headRotVec[2] : headRotVec[2];
    this.setQuatFromAxisAngleVec(hx, hy, hz, this.targetHeadQuat);

    const lSrc = mirror ? rightEyeRotVec : leftEyeRotVec;
    const rSrc = mirror ? leftEyeRotVec : rightEyeRotVec;
    this.setGaze(lSrc, 0, this.targetLeftEyeQuat);
    this.setGaze(rSrc, 1, this.targetRightEyeQuat);

    if (immediate) {
      this.currentWeights.set(this.targetWeights);
      this.currentHeadQuat.copy(this.targetHeadQuat);
      this.currentLeftEyeQuat.copy(this.targetLeftEyeQuat);
      this.currentRightEyeQuat.copy(this.targetRightEyeQuat);
      this.applyCurrentPoseToRig();
    }
  }

  /** Advances smooth interpolation by `dtSec` seconds and updates all morphs & bones. */
  update(dtSec: number): void {
    const dt = Math.min(0.06, Math.max(0.001, dtSec));
    const t = 1 - Math.pow(1 - this.smoothingLerp, dt * 30);
    const tEye = Math.min(
      1,
      1 - Math.pow(1 - Math.min(0.95, this.smoothingLerp * 1.25), dt * 30)
    );

    for (let i = 0; i < 68; i++) {
      this.currentWeights[i] += (this.targetWeights[i] - this.currentWeights[i]) * t;
    }
    this.currentHeadQuat.slerp(this.targetHeadQuat, t);
    this.currentLeftEyeQuat.slerp(this.targetLeftEyeQuat, tEye);
    this.currentRightEyeQuat.slerp(this.targetRightEyeQuat, tEye);

    this.applyCurrentPoseToRig();
  }

  /** Resets the character back to its neutral rest pose. */
  resetPose(): void {
    this.targetWeights.fill(0);
    this.currentWeights.fill(0);
    this.targetHeadQuat.identity();
    this.currentHeadQuat.identity();
    this.targetLeftEyeQuat.identity();
    this.currentLeftEyeQuat.identity();
    this.targetRightEyeQuat.identity();
    this.currentRightEyeQuat.identity();
    this.applyCurrentPoseToRig();
  }

  private setGaze(vector: Float32Array, side: 0 | 1, out: THREE.Quaternion): void {
    const w = this.targetWeights;
    // Prefer the measured rotation. For weights-only input invert the gaze
    // scales from applyEyeLookConverter, after mirroring both side and direction.
    let pitch = vector[0];
    let yaw = this.mirror ? -vector[1] : vector[1];
    if (!pitch && !yaw) {
      const deg = Math.PI / 180;
      pitch = deg * (30 * w[OpenXRIdx.EYES_LOOK_DOWN_L + side] - 15 * w[OpenXRIdx.EYES_LOOK_UP_L + side]);
      yaw = deg * (
        (side ? 30 : 35) * w[OpenXRIdx.EYES_LOOK_LEFT_L + side] -
        (side ? 35 : 30) * w[OpenXRIdx.EYES_LOOK_RIGHT_L + side]
      );
    }
    this.setQuatFromAxisAngleVec(pitch, yaw, 0, out);
    if (!this.boneSlots[3 + side]) return;
    for (let i = OpenXRIdx.EYES_LOOK_DOWN_L + side; i <= OpenXRIdx.EYES_LOOK_UP_R; i += 2) {
      w[i] *= this.lidFollow ? 1 - w[OpenXRIdx.EYES_CLOSED_L + side] : 0;
    }
    if (this.lidFollow) {
      // A blink already spans the whole globe. Fade the competing lid motions
      // so simultaneous squint, widening and gaze cannot invert the lids.
      const open = 1 - w[OpenXRIdx.EYES_CLOSED_L + side];
      w[OpenXRIdx.UPPER_LID_RAISER_L + side] *= open;
      w[OpenXRIdx.LID_TIGHTENER_L + side] *= open;
    }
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
    for (let b = 0; b < this.morphBindings.length; b++) {
      const { mesh, openxrToMorphs } = this.morphBindings[b];
      const influences = mesh.morphTargetInfluences;
      if (!influences) continue;
      for (let i = 0; i < 68; i++) {
        const mIdx = openxrToMorphs[i];
        if (mIdx >= 0 && mIdx < influences.length) {
          influences[mIdx] = this.currentWeights[i];
        }
      }
    }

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
      this.tmpQuat.setFromAxisAngle(this.tmpAxis, totalAngle * this.neckFractions[slot]);
      this.rotateFromRest(entry, this.tmpQuat);
    }

    if (this.boneSlots[3]) this.rotateFromRest(this.boneSlots[3], this.currentLeftEyeQuat);
    if (this.boneSlots[4]) this.rotateFromRest(this.boneSlots[4], this.currentRightEyeQuat);
  }
}
