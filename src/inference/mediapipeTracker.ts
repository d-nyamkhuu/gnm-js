import { FaceLandmarker, FilesetResolver, type FaceLandmarkerResult } from '@mediapipe/tasks-vision';
import { mat3ToRotVec, mulMat3, orthonormalizeMat3 } from '../gnm/math3d';

export interface MediaPipePrediction {
  valid: boolean;
  openxrWeights: Float32Array;
  headRotVec: Float32Array;
  leftEyeRotVec: Float32Array;
  rightEyeRotVec: Float32Array;
  /** 478 MediaPipe landmarks in full-image pixel coordinates `[x0, y0, ...]`, or empty if invalid. */
  imageCoords: Float32Array;
  landmarkCount: number;
  inferenceMs: number;
}

export interface MediaPipeRunOptions {
  expressionGain: number;
  smoothingAlpha: number;
  staticRefine?: boolean;
}

/**
 * Maps MediaPipe's 52 ARKit blendshape category names onto canonical 68 Khronos OpenXR
 * indices (`XR_ANDROID_face_tracking`). Some ARKit channels drive symmetric or paired
 * OpenXR channels (e.g., `browInnerUp` -> `InnerBrowRaiserL` + `InnerBrowRaiserR`).
 */
const ARKIT_TO_OPENXR: Record<string, readonly { idx: number; scale: number }[]> = {
  browDownLeft: [{ idx: 0, scale: 1 }],
  browDownRight: [{ idx: 1, scale: 1 }],
  cheekPuff: [
    { idx: 2, scale: 1 },
    { idx: 3, scale: 1 },
  ],
  cheekSquintLeft: [{ idx: 4, scale: 1 }],
  cheekSquintRight: [{ idx: 5, scale: 1 }],
  mouthShrugLower: [{ idx: 8, scale: 1 }],
  mouthShrugUpper: [{ idx: 9, scale: 1 }],
  mouthDimpleLeft: [{ idx: 10, scale: 1 }],
  mouthDimpleRight: [{ idx: 11, scale: 1 }],
  eyeBlinkLeft: [{ idx: 12, scale: 1 }],
  eyeBlinkRight: [{ idx: 13, scale: 1 }],
  eyeLookDownLeft: [{ idx: 14, scale: 1 }],
  eyeLookDownRight: [{ idx: 15, scale: 1 }],
  eyeLookOutLeft: [{ idx: 16, scale: 1 }],
  eyeLookInRight: [{ idx: 17, scale: 1 }],
  eyeLookInLeft: [{ idx: 18, scale: 1 }],
  eyeLookOutRight: [{ idx: 19, scale: 1 }],
  eyeLookUpLeft: [{ idx: 20, scale: 1 }],
  eyeLookUpRight: [{ idx: 21, scale: 1 }],
  browInnerUp: [
    { idx: 22, scale: 1 },
    { idx: 23, scale: 1 },
  ],
  jawOpen: [{ idx: 24, scale: 1 }],
  jawLeft: [{ idx: 25, scale: 1 }],
  jawRight: [{ idx: 26, scale: 1 }],
  jawForward: [{ idx: 27, scale: 1 }],
  eyeSquintLeft: [{ idx: 28, scale: 1 }],
  eyeSquintRight: [{ idx: 29, scale: 1 }],
  mouthFrownLeft: [{ idx: 30, scale: 1 }],
  mouthFrownRight: [{ idx: 31, scale: 1 }],
  mouthSmileLeft: [{ idx: 32, scale: 1 }],
  mouthSmileRight: [{ idx: 33, scale: 1 }],
  mouthFunnel: [
    { idx: 34, scale: 1 },
    { idx: 35, scale: 1 },
    { idx: 36, scale: 1 },
    { idx: 37, scale: 1 },
  ],
  mouthPressLeft: [
    { idx: 38, scale: 1 },
    { idx: 48, scale: 0.45 },
  ],
  mouthPressRight: [
    { idx: 39, scale: 1 },
    { idx: 49, scale: 0.45 },
  ],
  mouthPucker: [
    { idx: 40, scale: 1 },
    { idx: 41, scale: 1 },
  ],
  mouthStretchLeft: [{ idx: 42, scale: 1 }],
  mouthStretchRight: [{ idx: 43, scale: 1 }],
  mouthRollLower: [
    { idx: 44, scale: 1 },
    { idx: 46, scale: 1 },
  ],
  mouthRollUpper: [
    { idx: 45, scale: 1 },
    { idx: 47, scale: 1 },
  ],
  mouthClose: [{ idx: 50, scale: 1 }],
  mouthLowerDownLeft: [{ idx: 51, scale: 1 }],
  mouthLowerDownRight: [{ idx: 52, scale: 1 }],
  mouthLeft: [{ idx: 53, scale: 1 }],
  mouthRight: [{ idx: 54, scale: 1 }],
  noseSneerLeft: [{ idx: 55, scale: 1 }],
  noseSneerRight: [{ idx: 56, scale: 1 }],
  browOuterUpLeft: [{ idx: 57, scale: 1 }],
  browOuterUpRight: [{ idx: 58, scale: 1 }],
  eyeWideLeft: [{ idx: 59, scale: 1 }],
  eyeWideRight: [{ idx: 60, scale: 1 }],
  mouthUpperUpLeft: [{ idx: 61, scale: 1 }],
  mouthUpperUpRight: [{ idx: 62, scale: 1 }],
};

/** Subset of MediaPipe 478-landmark contour polylines for lightweight PiP overlay. */
export const MEDIAPIPE_CONTOUR_POLYLINES: readonly (readonly number[])[] = [
  // Face oval
  [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
    148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10,
  ],
  // Left eyebrow
  [276, 283, 282, 295, 285, 300, 293, 334, 296, 336],
  // Right eyebrow
  [46, 53, 52, 65, 55, 70, 63, 105, 66, 107],
  // Left eye
  [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466, 263],
  // Right eye
  [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 33],
  // Nose bridge + nostrils
  [168, 6, 197, 195, 5, 4, 1, 19, 94, 2],
  [98, 97, 2, 326, 327],
  // Outer lips
  [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61],
  // Inner lips
  [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78],
];

export const MEDIAPIPE_IRIS_INDICES: readonly number[] = [
  468, 469, 470, 471, 472, 473, 474, 475, 476, 477,
];

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/**
 * Self-hosted Turbo 30-60 FPS face & OpenXR tracker powered by `@mediapipe/tasks-vision`
 * Face Landmarker (~0.15 GFLOPs — 60x lighter than GNM `glr_head_small`), keeping mobile
 * GPUs cool for sustained 30-60 FPS without thermal clock throttling.
 */
export class MediaPipeTurboTracker {
  private readonly landmarker: FaceLandmarker;
  public readonly delegate: 'CPU' | 'GPU';
  public readonly backendLabel: string;
  public readonly shortBadgeLabel: string;

  private lastTimestampMs = 0;
  private runningMode: 'VIDEO' | 'IMAGE' = 'VIDEO';

  private readonly rawWeights = new Float32Array(68);
  private readonly smoothedWeights = new Float32Array(68);
  private hasSmoothedWeights = false;

  private readonly headRotMat = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  private readonly relHeadRotMat = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  private readonly neutralHeadRotInv = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  private hasNeutralRef = false;

  private readonly headRotVec = new Float32Array(3);
  private readonly smoothedHeadRotVec = new Float32Array(3);
  private hasSmoothedHead = false;

  private readonly leftEyeRotVec = new Float32Array(3);
  private readonly rightEyeRotVec = new Float32Array(3);
  /** Gaze before the neutral offset is subtracted, so Zero Pose can be pressed repeatedly. */
  private readonly rawLeftEye = new Float32Array(3);
  private readonly rawRightEye = new Float32Array(3);
  private readonly neutralLeftEye = new Float32Array(3);
  private readonly neutralRightEye = new Float32Array(3);

  private readonly imageCoords = new Float32Array(478 * 2);

  private constructor(landmarker: FaceLandmarker, delegate: 'CPU' | 'GPU') {
    this.landmarker = landmarker;
    this.delegate = delegate;
    this.backendLabel = `MediaPipe Turbo (${delegate})`;
    this.shortBadgeLabel = `Turbo MP-${delegate}`;
  }

  static async create(options?: {
    delegate?: 'CPU' | 'GPU';
    assetsBaseUrl?: string;
    wasmPath?: string;
    modelAssetPath?: string;
  }): Promise<MediaPipeTurboTracker> {
    const params = new URLSearchParams(
      typeof window !== 'undefined' ? window.location.search : ''
    );
    const paramDel = params.get('mpDelegate')?.toUpperCase();

    // MediaPipe Face Landmarker is only ~0.15 GFLOPs: WASM SIMD XNNPACK (`CPU`) runs in
    // 3-8 ms on desktop (Windows/macOS/Linux) and 8-12 ms on mobile (iOS/Android) with ZERO
    // WebGL2 context clashes, ZERO gl.readPixels stalls, and ZERO ANGLE/SwiftShader freezes.
    let preferred: 'CPU' | 'GPU' = 'CPU';
    if (options?.delegate === 'CPU' || options?.delegate === 'GPU') {
      preferred = options.delegate;
    } else if (paramDel === 'CPU' || paramDel === 'GPU') {
      preferred = paramDel;
    }

    const rootBase = options?.assetsBaseUrl
      ? options.assetsBaseUrl.endsWith('/')
        ? options.assetsBaseUrl
        : `${options.assetsBaseUrl}/`
      : './';
    const baseUrl = new URL('mediapipe/', new URL(rootBase, window.location.href)).href;
    const wasmPath = options?.wasmPath ?? `${baseUrl}wasm`;
    const modelAssetPath = options?.modelAssetPath ?? `${baseUrl}face_landmarker.task`;

    const fileset = await FilesetResolver.forVisionTasks(wasmPath);

    const tryCreate = async (delegate: 'CPU' | 'GPU') => {
      return FaceLandmarker.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath,
          delegate,
        },
        runningMode: 'VIDEO',
        numFaces: 1,
        minFaceDetectionConfidence: 0.45,
        minFacePresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: true,
      });
    };

    try {
      const landmarker = await tryCreate(preferred);
      return new MediaPipeTurboTracker(landmarker, preferred);
    } catch (err) {
      if (preferred === 'GPU') {
        console.warn('[MediaPipeTurbo] GPU delegate failed, falling back to CPU:', err);
        const landmarker = await tryCreate('CPU');
        return new MediaPipeTurboTracker(landmarker, 'CPU');
      }
      throw err;
    }
  }

  /**
   * Selects independent photos (`IMAGE`) or a tracked stream (`VIDEO`). In `VIDEO` mode the
   * landmarker starts from the previous frame's face, which would carry over between photos.
   */
  async setRunningMode(mode: 'VIDEO' | 'IMAGE'): Promise<void> {
    if (mode === this.runningMode) return;
    await this.landmarker.setOptions({ runningMode: mode });
    this.runningMode = mode;
  }

  resetTracking(): void {
    this.hasSmoothedWeights = false;
    this.hasSmoothedHead = false;
    this.smoothedWeights.fill(0);
    this.smoothedHeadRotVec.fill(0);
  }

  calibrateNeutralPose(): void {
    const r = this.headRotMat;
    this.neutralHeadRotInv[0] = r[0];
    this.neutralHeadRotInv[1] = r[3];
    this.neutralHeadRotInv[2] = r[6];
    this.neutralHeadRotInv[3] = r[1];
    this.neutralHeadRotInv[4] = r[4];
    this.neutralHeadRotInv[5] = r[7];
    this.neutralHeadRotInv[6] = r[2];
    this.neutralHeadRotInv[7] = r[5];
    this.neutralHeadRotInv[8] = r[8];
    this.neutralLeftEye.set(this.rawLeftEye);
    this.neutralRightEye.set(this.rawRightEye);
    this.hasNeutralRef = true;
    this.smoothedHeadRotVec.fill(0);
    this.hasSmoothedHead = false;
  }

  clearNeutralCalibration(): void {
    this.hasNeutralRef = false;
    this.neutralHeadRotInv.set([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    this.neutralLeftEye.fill(0);
    this.neutralRightEye.fill(0);
  }

  predictFrame(
    source: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement,
    srcWidth: number,
    srcHeight: number,
    opts: MediaPipeRunOptions
  ): MediaPipePrediction {
    const t0 = performance.now();
    // A failure here is an engine error, not a missing face, so it is left to the caller.
    let result: FaceLandmarkerResult;
    if (this.runningMode === 'IMAGE') {
      result = this.landmarker.detect(source);
    } else {
      const ts = Math.max(this.lastTimestampMs + 1, Math.round(t0));
      this.lastTimestampMs = ts;
      result = this.landmarker.detectForVideo(source, ts);
    }

    const landmarks = result.faceLandmarks?.[0];
    const blendshapes = result.faceBlendshapes?.[0]?.categories;
    const matrix = result.facialTransformationMatrixes?.[0];

    if (!landmarks || landmarks.length === 0 || !blendshapes || blendshapes.length === 0) {
      return {
        valid: false,
        openxrWeights: this.smoothedWeights,
        headRotVec: this.headRotVec,
        leftEyeRotVec: this.leftEyeRotVec,
        rightEyeRotVec: this.rightEyeRotVec,
        imageCoords: this.imageCoords,
        landmarkCount: 0,
        inferenceMs: performance.now() - t0,
      };
    }

    // 1. Project normalized [0..1] 478 landmarks into full-image pixels for PiP overlay
    const lmCount = Math.min(478, landmarks.length);
    for (let i = 0; i < lmCount; i++) {
      this.imageCoords[i * 2] = landmarks[i].x * srcWidth;
      this.imageCoords[i * 2 + 1] = landmarks[i].y * srcHeight;
    }

    // 2. Map 52 ARKit blendshapes -> 68 Khronos OpenXR blendshapes
    this.rawWeights.fill(0);
    const gain = opts.expressionGain;
    let eyeLookUpL = 0,
      eyeLookDownL = 0,
      eyeLookInL = 0,
      eyeLookOutL = 0;
    let eyeLookUpR = 0,
      eyeLookDownR = 0,
      eyeLookInR = 0,
      eyeLookOutR = 0;

    for (let i = 0; i < blendshapes.length; i++) {
      const cat = blendshapes[i];
      const name = cat.categoryName;
      const score = cat.score;

      if (name === 'eyeLookUpLeft') eyeLookUpL = score;
      else if (name === 'eyeLookDownLeft') eyeLookDownL = score;
      else if (name === 'eyeLookInLeft') eyeLookInL = score;
      else if (name === 'eyeLookOutLeft') eyeLookOutL = score;
      else if (name === 'eyeLookUpRight') eyeLookUpR = score;
      else if (name === 'eyeLookDownRight') eyeLookDownR = score;
      else if (name === 'eyeLookInRight') eyeLookInR = score;
      else if (name === 'eyeLookOutRight') eyeLookOutR = score;

      const targets = ARKIT_TO_OPENXR[name];
      if (!targets) continue;
      // Don't over-amplify eye blinks with expressionGain
      const isBlink = name === 'eyeBlinkLeft' || name === 'eyeBlinkRight';
      const scaled = isBlink ? score : score * gain;
      for (let t = 0; t < targets.length; t++) {
        const entry = targets[t];
        const v = clamp01(scaled * entry.scale);
        if (v > this.rawWeights[entry.idx]) {
          this.rawWeights[entry.idx] = v;
        }
      }
    }

    // Subtle eyelid damping when looking down (matches OpenXR EyeLookConverter)
    this.rawWeights[12] = Math.max(0, this.rawWeights[12] - 0.35 * this.rawWeights[14]);
    this.rawWeights[13] = Math.max(0, this.rawWeights[13] - 0.35 * this.rawWeights[15]);

    // Exponential temporal smoothing on blendshapes (keep blinks crisp)
    const alpha = opts.staticRefine ? 0 : Math.max(0, Math.min(0.85, opts.smoothingAlpha));
    if (!this.hasSmoothedWeights || alpha <= 0) {
      this.smoothedWeights.set(this.rawWeights);
      this.hasSmoothedWeights = true;
    } else {
      for (let i = 0; i < 68; i++) {
        const a = i === 12 || i === 13 ? alpha * 0.35 : alpha;
        this.smoothedWeights[i] = this.smoothedWeights[i] * a + this.rawWeights[i] * (1 - a);
      }
    }

    // 3. Convert eye-look blendshapes to eyeball bone axis-angle vectors (radians)
    const rawLx = eyeLookDownL * 0.45 - eyeLookUpL * 0.28;
    const rawLy = eyeLookOutL * 0.52 - eyeLookInL * 0.48;
    const rawRx = eyeLookDownR * 0.45 - eyeLookUpR * 0.28;
    const rawRy = eyeLookInR * 0.48 - eyeLookOutR * 0.52;

    // 80/20 binocular coupling matching Google's openxr_avatar.py
    this.rawLeftEye[0] = 0.8 * rawLx + 0.2 * rawRx;
    this.rawLeftEye[1] = 0.8 * rawLy + 0.2 * rawRy;
    this.rawRightEye[0] = 0.8 * rawRx + 0.2 * rawLx;
    this.rawRightEye[1] = 0.8 * rawRy + 0.2 * rawLy;
    // The neutral vectors stay zero until Zero Pose is used.
    for (let i = 0; i < 3; i++) {
      this.leftEyeRotVec[i] = this.rawLeftEye[i] - this.neutralLeftEye[i];
      this.rightEyeRotVec[i] = this.rawRightEye[i] - this.neutralRightEye[i];
    }

    // 4. Extract 3D head rotation from facialTransformationMatrix (right-handed Y-up +Z toward camera)
    if (matrix && matrix.data && matrix.data.length >= 16) {
      const d = matrix.data;
      const isColMajor = Math.abs(d[14]) >= Math.abs(d[11]);
      if (isColMajor) {
        this.headRotMat[0] = d[0];
        this.headRotMat[1] = d[4];
        this.headRotMat[2] = d[8];
        this.headRotMat[3] = d[1];
        this.headRotMat[4] = d[5];
        this.headRotMat[5] = d[9];
        this.headRotMat[6] = d[2];
        this.headRotMat[7] = d[6];
        this.headRotMat[8] = d[10];
      } else {
        this.headRotMat[0] = d[0];
        this.headRotMat[1] = d[1];
        this.headRotMat[2] = d[2];
        this.headRotMat[3] = d[4];
        this.headRotMat[4] = d[5];
        this.headRotMat[5] = d[6];
        this.headRotMat[6] = d[8];
        this.headRotMat[7] = d[9];
        this.headRotMat[8] = d[10];
      }
      orthonormalizeMat3(this.headRotMat);

      const outMat = this.hasNeutralRef ? this.relHeadRotMat : this.headRotMat;
      if (this.hasNeutralRef) {
        mulMat3(this.headRotMat, this.neutralHeadRotInv, this.relHeadRotMat);
      }
      mat3ToRotVec(outMat, this.headRotVec);

      // Speed-adaptive One-Euro filter with 0.0025 rad deadband for rock-solid static pose
      if (opts.staticRefine || !this.hasSmoothedHead || alpha <= 0) {
        this.smoothedHeadRotVec.set(this.headRotVec);
        this.hasSmoothedHead = true;
      } else {
        const dx = this.headRotVec[0] - this.smoothedHeadRotVec[0];
        const dy = this.headRotVec[1] - this.smoothedHeadRotVec[1];
        const dz = this.headRotVec[2] - this.smoothedHeadRotVec[2];
        const deltaAngle = Math.hypot(dx, dy, dz);
        if (deltaAngle > 0.0025) {
          const minAlpha = Math.max(0.1, 0.25 * (1 - alpha * 0.65));
          const speedMix = Math.min(1, (deltaAngle - 0.0025) / 0.045);
          const a = minAlpha + (0.85 - minAlpha) * speedMix;
          this.smoothedHeadRotVec[0] += dx * a;
          this.smoothedHeadRotVec[1] += dy * a;
          this.smoothedHeadRotVec[2] += dz * a;
        }
        this.headRotVec.set(this.smoothedHeadRotVec);
      }
    }

    return {
      valid: true,
      openxrWeights: this.smoothedWeights,
      headRotVec: this.headRotVec,
      leftEyeRotVec: this.leftEyeRotVec,
      rightEyeRotVec: this.rightEyeRotVec,
      imageCoords: this.imageCoords,
      landmarkCount: lmCount,
      inferenceMs: performance.now() - t0,
    };
  }

  dispose(): void {
    try {
      this.landmarker.close();
    } catch {
      // ignore close errors
    }
  }
}
