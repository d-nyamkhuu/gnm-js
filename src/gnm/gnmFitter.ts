import { GnmLandmarkModel } from './gnmLandmarkModel';
import {
  mat3ToRotVec,
  mulMat3,
  orthonormalizeMat3,
  rotVecToMat3,
  solveSpdCholesky,
} from './math3d';

export interface FitResult {
  /** Full 383-dim GNM v4.0 HEAD PCA expression vector for ExpressionMapper. */
  pcaExpression383: Float32Array;
  /** Row-major 3x3 head rotation matrix in Y-up camera space (`R = I` faces camera). */
  headRotationMat3: Float32Array;
  /** Head rotation as axis-angle `[rx, ry, rz]` (radians, Y-up). */
  headRotVec: Float32Array;
  /** Left eye gaze rotation as axis-angle `[rx, ry, rz]` (radians, Y-up). */
  leftEyeRotVec: Float32Array;
  /** Right eye gaze rotation as axis-angle `[rx, ry, rz]` (radians, Y-up). */
  rightEyeRotVec: Float32Array;
  /** 3D translation `[tx, ty, tz]` of head pivot in meters (`tz > 0` distance from camera). */
  translation: Float32Array;
  /** Mean 2D reprojection error across face landmarks in pixels. */
  reprojectionErrorPx: number;
  /** Total fitting time in milliseconds. */
  fitMs: number;
}

export interface FitterConfig {
  /** Enable online face-shape identity calibration across frames. */
  calibrateIdentity: boolean;
  /** Temporal smoothness weight `[0 .. 1]` controlling damping between frames. */
  temporalSmoothness: number;
  /** Expression amplitude multiplier (default 1.0). */
  expressionGain: number;
  /** Run extra outer pose/identity/expression iterations (for single static images). */
  staticRefine?: boolean;
}

/** Frames used to calibrate the face shape before it is locked. */
const IDENTITY_FRAMES = 45;
const IDENTITY_BASELINE_FRAMES = 30;
const IDENTITY_MISMATCH_RATIO = 1.6;
/** cos(20°): turned further, the calibrated face fits up to 1.7x worse as well. */
const IDENTITY_CHECK_MIN_FACING = 0.94;

const MAX_EYE_UP_RAD = (16 * Math.PI) / 180;
const MAX_EYE_DOWN_RAD = (26 * Math.PI) / 180;
const MAX_EYE_YAW_RAD = (30 * Math.PI) / 180;

/**
 * Real-time 3D Gauss-Newton GNM v4.0 Landmark Fitter.
 *
 * Fits 729 2D facial + tongue + iris landmarks from GLR to the 729-vertex GNM
 * head basis in < 1.5 ms/frame on mobile CPUs:
 *  1. Weighted 6-DoF rigid head pose `(R, t)` on front-facing rigid anchors + face points.
 *  2. Optional gentle online identity calibration (`48` head PCA components).
 *  3. Regional block-diagonal Gauss-Newton PCA expression solve (`32 + 32 + 64 + 24` dims)
 *     with inverse-variance landmark weighting, Gaussian prior, and temporal damping.
 *  4. Eye-socket-compensated bilateral 2-DoF eye gaze solve on the 16 iris landmarks.
 */
export class GnmLandmarkFitter {
  private readonly model: GnmLandmarkModel;

  // Persistent warm-start state across frames
  private initialized = false;
  private readonly headRotMat = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  private readonly headRotVec = new Float32Array(3);
  private readonly smoothedHeadRotVec = new Float32Array(3);
  private hasSmoothedHead = false;
  private readonly translation = new Float32Array([0, 0, 0.65]);
  private readonly identity: Float32Array;
  private readonly activeExp: Float32Array;
  private readonly prevActiveExp: Float32Array;
  private readonly pcaExpression383: Float32Array;

  private readonly leftEyeRotVec = new Float32Array(3);
  private readonly rightEyeRotVec = new Float32Array(3);

  // Neutral calibration offset (head & eye gaze reference)
  private hasNeutralRef = false;
  private readonly neutralHeadRotInv = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  private readonly neutralLeftEye = new Float32Array(3);
  private readonly neutralRightEye = new Float32Array(3);
  private readonly eyeBaselineAccumL = new Float32Array(3);
  private readonly eyeBaselineAccumR = new Float32Array(3);
  private eyeBaselineFrames = 0;
  private identityFrames = 0;
  // Detects a different face after the identity is locked (see `checkIdentity`)
  private identityFitError = 0;
  private identityFitFrames = 0;
  private identityMismatchFrames = 0;
  private faceReacquired = false;
  private newFacePending = false;

  // Pre-allocated scratch buffers (zero GC churn per frame)
  private readonly lmWeights: Float32Array;
  private readonly neutralVerts: Float32Array; // template + identity
  private readonly shapedVerts: Float32Array; // template + identity + expression
  private readonly joints: Float32Array; // 4 * 3
  private readonly deltaRotMat = new Float32Array(9);
  private readonly tmpMat = new Float32Array(9);
  private readonly eyeRotMat = new Float32Array(9);
  private readonly relHeadRotMat = new Float32Array(9);

  // Linear system scratch (max block size = 64)
  private readonly matA = new Float64Array(64 * 64);
  private readonly vecB = new Float64Array(64);
  private readonly vecX = new Float64Array(64);
  private readonly poseA = new Float64Array(6 * 6);
  private readonly poseB = new Float64Array(6);
  private readonly poseX = new Float64Array(6);

  constructor(model: GnmLandmarkModel) {
    this.model = model;
    this.identity = new Float32Array(model.kIdentity);
    this.activeExp = new Float32Array(model.kExpression);
    this.prevActiveExp = new Float32Array(model.kExpression);
    this.pcaExpression383 = new Float32Array(model.meta.fullExpressionDim);
    this.lmWeights = new Float32Array(model.numLandmarks);
    this.neutralVerts = new Float32Array(model.numLandmarks * 3);
    this.shapedVerts = new Float32Array(model.numLandmarks * 3);
    this.joints = new Float32Array(model.numJoints * 3);

    this.rebuildIdentityGeometry();
    this.shapedVerts.set(this.neutralVerts);
  }

  /**
   * Resets all tracking, identity, and expression state.
   * Zero Pose calibration is cleared too unless `keepNeutral` is set.
   */
  reset(options: { keepNeutral?: boolean } = {}): void {
    this.initialized = false;
    this.headRotMat.set([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    this.headRotVec.fill(0);
    this.smoothedHeadRotVec.fill(0);
    this.hasSmoothedHead = false;
    this.translation.set([0, 0, 0.65]);
    this.identity.fill(0);
    this.activeExp.fill(0);
    this.prevActiveExp.fill(0);
    this.pcaExpression383.fill(0);
    this.leftEyeRotVec.fill(0);
    this.rightEyeRotVec.fill(0);
    if (!options.keepNeutral || !this.hasNeutralRef) this.clearNeutralCalibration();
    this.identityFrames = 0;
    this.identityFitError = 0;
    this.identityFitFrames = 0;
    this.identityMismatchFrames = 0;
    this.faceReacquired = false;
    this.newFacePending = false;
    this.rebuildIdentityGeometry();
    this.shapedVerts.set(this.neutralVerts);
  }

  /** Call when the face left the view, so whoever appears next is checked quickly. */
  notifyTrackingLost(): void {
    this.initialized = false;
    this.hasSmoothedHead = false;
    this.activeExp.fill(0);
    this.shapedVerts.set(this.neutralVerts);
    this.identityMismatchFrames = 0;
    this.faceReacquired = true;
  }

  /**
   * The identity is locked after `IDENTITY_FRAMES`. A different person then fits much worse
   * than the calibrated one did. Returns true once that has lasted long enough to
   * rule out a passing expression or motion blur. Only frontal frames are judged.
   */
  private checkIdentity(relativeError: number): boolean {
    if (this.headRotMat[8] < IDENTITY_CHECK_MIN_FACING) return false;
    if (this.identityFitFrames < IDENTITY_BASELINE_FRAMES) {
      this.identityFitFrames++;
      this.identityFitError += (relativeError - this.identityFitError) / this.identityFitFrames;
      return false;
    }
    if (relativeError <= this.identityFitError * IDENTITY_MISMATCH_RATIO) {
      this.identityMismatchFrames = 0;
      this.faceReacquired = false;
      return false;
    }
    this.identityMismatchFrames++;
    return this.identityMismatchFrames >= (this.faceReacquired ? 12 : 45);
  }

  /** Anchors the current head & eye gaze pose as neutral (zero pose). */
  calibrateNeutralPose(): void {
    // Store R^T as inverse of current head rotation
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
    this.neutralLeftEye.set(this.leftEyeRotVec);
    this.neutralRightEye.set(this.rightEyeRotVec);
    this.eyeBaselineFrames = 6;
    this.hasNeutralRef = true;
    this.smoothedHeadRotVec.fill(0);
    this.hasSmoothedHead = false;
  }

  clearNeutralCalibration(): void {
    this.hasNeutralRef = false;
    this.neutralHeadRotInv.set([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    this.neutralLeftEye.fill(0);
    this.neutralRightEye.fill(0);
    this.eyeBaselineAccumL.fill(0);
    this.eyeBaselineAccumR.fill(0);
    this.eyeBaselineFrames = 0;
  }

  /**
   * Runs one real-time 3D fitting step on GLR's 729 2D landmarks.
   */
  fit(
    landmarks2d: Float32Array,
    imageSigmas: Float32Array,
    imgWidth: number,
    imgHeight: number,
    config: FitterConfig
  ): FitResult {
    const t0 = performance.now();
    if (this.newFacePending) this.reset({ keepNeutral: true });

    const f = 1.15 * Math.max(imgWidth, imgHeight);
    const cx = imgWidth * 0.5;
    const cy = imgHeight * 0.5;

    // 1. Compute robust inverse-variance weights & face scale
    const faceScalePx = this.computeLandmarkWeights(landmarks2d, imageSigmas, imgWidth, imgHeight);

    // 2. Initialize rigid pose on first valid frame
    if (!this.initialized) {
      this.initializePoseFromAnchors(landmarks2d, f, cx, cy, faceScalePx);
      this.initialized = true;
    }

    const warmTracking = !config.staticRefine && this.identityFrames > 3;
    const outerPasses = config.staticRefine ? 2 : 1;
    const tempWeight = config.staticRefine ? 0 : 0.2 + config.temporalSmoothness * 3.5;
    this.prevActiveExp.set(this.activeExp);

    for (let pass = 0; pass < outerPasses; pass++) {
      // Stage A: Rigid 6-DoF head pose on front-facing rigid upper-face anchors first
      const rigidIters = warmTracking ? 2 : pass === 0 ? 6 : 3;
      this.solveRigidPose(landmarks2d, f, cx, cy, this.model.meta.landmarkGroups.rigidAnchors, rigidIters);
      if (!warmTracking && (pass > 0 || this.identityFrames > 0)) {
        this.solveRigidPose(landmarks2d, f, cx, cy, this.model.faceLandmarks, 2);
      }

      // Stage B: Online or static identity calibration
      if (config.calibrateIdentity && (config.staticRefine || this.identityFrames < IDENTITY_FRAMES)) {
        this.updateIdentityOnline(landmarks2d, f, cx, cy, config.staticRefine ? 0.35 : undefined);
        this.identityFrames++;
        this.rebuildIdentityGeometry();
        this.rebuildShapedGeometry();
      }

      // Stage C: Regional block-diagonal Gauss-Newton PCA expression solve
      this.solveRegionalExpressions(landmarks2d, f, cx, cy, tempWeight, warmTracking ? 1 : 2);
      this.rebuildShapedGeometry();

      // Fine rigid pose polish after expressions deform jaw/brows
      this.solveRigidPose(landmarks2d, f, cx, cy, this.model.faceLandmarks, warmTracking ? 2 : 1);
    }

    // Stage D: Eye-socket-compensated bilateral 2-DoF eye gaze solve
    this.solveEyeGaze(
      landmarks2d,
      f,
      cx,
      cy,
      this.model.meta.landmarkGroups.leftEye,
      this.model.meta.landmarkGroups.leftEyeSocket,
      2,
      this.leftEyeRotVec,
      config.staticRefine ? 0 : config.temporalSmoothness
    );
    this.solveEyeGaze(
      landmarks2d,
      f,
      cx,
      cy,
      this.model.meta.landmarkGroups.rightEye,
      this.model.meta.landmarkGroups.rightEyeSocket,
      3,
      this.rightEyeRotVec,
      config.staticRefine ? 0 : config.temporalSmoothness
    );

    // Binocular eye coupling (80/20 blend matching Google openxr_avatar.py)
    const lx = this.leftEyeRotVec[0];
    const ly = this.leftEyeRotVec[1];
    const rx = this.rightEyeRotVec[0];
    const ry = this.rightEyeRotVec[1];
    this.leftEyeRotVec[0] = 0.8 * lx + 0.2 * rx;
    this.leftEyeRotVec[1] = 0.8 * ly + 0.2 * ry;
    this.rightEyeRotVec[0] = 0.8 * rx + 0.2 * lx;
    this.rightEyeRotVec[1] = 0.8 * ry + 0.2 * ly;

    // Automatic 6-frame neutral eye gaze stabilization for video/camera streams
    // (mirrors `stabilization_frames=6` in Google `openxr_avatar.py`)
    if (!config.staticRefine && !this.hasNeutralRef && this.eyeBaselineFrames < 6) {
      this.eyeBaselineFrames++;
      this.eyeBaselineAccumL[0] += this.leftEyeRotVec[0];
      this.eyeBaselineAccumL[1] += this.leftEyeRotVec[1];
      this.eyeBaselineAccumR[0] += this.rightEyeRotVec[0];
      this.eyeBaselineAccumR[1] += this.rightEyeRotVec[1];
      const inv = 1 / this.eyeBaselineFrames;
      this.neutralLeftEye[0] = this.eyeBaselineAccumL[0] * inv;
      this.neutralLeftEye[1] = this.eyeBaselineAccumL[1] * inv;
      this.neutralRightEye[0] = this.eyeBaselineAccumR[0] * inv;
      this.neutralRightEye[1] = this.eyeBaselineAccumR[1] * inv;
    }

    // Scatter solved active regional PCA dims into the full 383-dim vector
    this.pcaExpression383.fill(0);
    const expIndices = this.model.meta.expressionIndices;
    const gain = config.expressionGain;
    for (let k = 0; k < this.model.kExpression; k++) {
      // Clamp to plausible PCA standard deviations [-4.5, 4.5]
      const val = this.activeExp[k] * gain;
      this.pcaExpression383[expIndices[k]] = val < -4.5 ? -4.5 : val > 4.5 ? 4.5 : val;
    }

    // Apply optional neutral reference calibration for head & eye baseline
    const outHeadMat = this.hasNeutralRef ? this.relHeadRotMat : this.headRotMat;
    if (this.hasNeutralRef) {
      mulMat3(this.headRotMat, this.neutralHeadRotInv, this.relHeadRotMat);
    }
    mat3ToRotVec(outHeadMat, this.headRotVec);

    // Speed-adaptive One-Euro filter on head rotation: kills sub-degree micro-shake
    // on still faces/static frames while staying snappy on real head turns.
    if (config.staticRefine || !this.hasSmoothedHead || config.temporalSmoothness <= 0) {
      this.smoothedHeadRotVec.set(this.headRotVec);
      this.hasSmoothedHead = true;
    } else {
      const dx = this.headRotVec[0] - this.smoothedHeadRotVec[0];
      const dy = this.headRotVec[1] - this.smoothedHeadRotVec[1];
      const dz = this.headRotVec[2] - this.smoothedHeadRotVec[2];
      const deltaAngle = Math.hypot(dx, dy, dz);
      // Deadband < 0.0025 rad (~0.14 deg); smooth ramp from low alpha to snappy 0.85
      if (deltaAngle > 0.0025) {
        const minAlpha = Math.max(0.08, 0.22 * (1 - config.temporalSmoothness * 0.65));
        const speedMix = Math.min(1, (deltaAngle - 0.0025) / 0.045);
        const alpha = minAlpha + (0.85 - minAlpha) * speedMix;
        this.smoothedHeadRotVec[0] += dx * alpha;
        this.smoothedHeadRotVec[1] += dy * alpha;
        this.smoothedHeadRotVec[2] += dz * alpha;
      }
      this.headRotVec.set(this.smoothedHeadRotVec);
    }

    const useEyeBaseline = this.hasNeutralRef || (!config.staticRefine && this.eyeBaselineFrames > 0);
    const outLeftEye = new Float32Array([
      this.leftEyeRotVec[0] - (useEyeBaseline ? this.neutralLeftEye[0] : 0),
      this.leftEyeRotVec[1] - (useEyeBaseline ? this.neutralLeftEye[1] : 0),
      0,
    ]);
    const outRightEye = new Float32Array([
      this.rightEyeRotVec[0] - (useEyeBaseline ? this.neutralRightEye[0] : 0),
      this.rightEyeRotVec[1] - (useEyeBaseline ? this.neutralRightEye[1] : 0),
      0,
    ]);

    const reprojErr = this.computeReprojectionError(landmarks2d, f, cx, cy);
    const identityLocked =
      config.calibrateIdentity && !config.staticRefine && this.identityFrames >= IDENTITY_FRAMES;
    if (identityLocked && this.checkIdentity(reprojErr / faceScalePx)) {
      // Applied by the next call: the result below shares this fitter's buffers.
      this.newFacePending = true;
    }

    return {
      pcaExpression383: this.pcaExpression383,
      headRotationMat3: outHeadMat,
      headRotVec: this.headRotVec,
      leftEyeRotVec: outLeftEye,
      rightEyeRotVec: outRightEye,
      translation: this.translation,
      reprojectionErrorPx: reprojErr,
      fitMs: performance.now() - t0,
    };
  }

  private computeLandmarkWeights(
    landmarks2d: Float32Array,
    imageSigmas: Float32Array,
    imgW: number,
    imgH: number
  ): number {
    const n = this.model.numLandmarks;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (let i = 0; i < n; i++) {
      const x = landmarks2d[i * 2];
      const y = landmarks2d[i * 2 + 1];
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    const faceScale = Math.max(40, Math.max(maxX - minX, maxY - minY));
    const sigmaFloor = Math.max(1.5, faceScale * 0.008);
    const invScale2 = 1 / (sigmaFloor * sigmaFloor);

    for (let i = 0; i < n; i++) {
      const x = landmarks2d[i * 2];
      const y = landmarks2d[i * 2 + 1];
      const s = imageSigmas[i];
      if (
        !Number.isFinite(x) ||
        !Number.isFinite(y) ||
        !Number.isFinite(s) ||
        x < -imgW * 0.15 ||
        x > imgW * 1.15 ||
        y < -imgH * 0.15 ||
        y > imgH * 1.15
      ) {
        this.lmWeights[i] = 0;
        continue;
      }
      // Normalized weight in (0, 1] scaled so typical confident landmarks ~ 1.0
      const denom = s * s + sigmaFloor * sigmaFloor;
      this.lmWeights[i] = Math.min(1.0, (sigmaFloor * sigmaFloor) / denom) * (1.0 / (1.0 + 0.0 * invScale2));
    }

    // Give tongue landmarks extra care: downweight when GLR sigma is high (mouth closed)
    const tongue = this.model.meta.landmarkGroups.tongue;
    for (let t = 0; t < tongue.length; t++) {
      const li = tongue[t];
      const relSigma = imageSigmas[li] / faceScale;
      if (relSigma > 0.032) {
        this.lmWeights[li] *= 0.05;
      }
    }

    return faceScale;
  }

  private initializePoseFromAnchors(
    landmarks2d: Float32Array,
    f: number,
    cx: number,
    cy: number,
    faceScalePx: number
  ): void {
    // Estimate rough depth from GNM head physical width (~0.17 m across face landmarks)
    const anchors = this.model.meta.landmarkGroups.rigidAnchors;
    let sumU = 0, sumV = 0, count = 0;
    let sumMx = 0, sumMy = 0, sumMz = 0;
    const hpX = this.joints[3], hpY = this.joints[4], hpZ = this.joints[5];

    for (let i = 0; i < anchors.length; i++) {
      const li = anchors[i];
      if (this.lmWeights[li] <= 0) continue;
      sumU += landmarks2d[li * 2];
      sumV += landmarks2d[li * 2 + 1];
      sumMx += this.neutralVerts[li * 3] - hpX;
      sumMy += this.neutralVerts[li * 3 + 1] - hpY;
      sumMz += this.neutralVerts[li * 3 + 2] - hpZ;
      count++;
    }

    if (count === 0) return;
    const meanU = sumU / count;
    const meanV = sumV / count;
    const meanMx = sumMx / count;
    const meanMy = sumMy / count;
    const meanMz = sumMz / count;

    const tz = Math.max(0.25, Math.min(3.0, (0.21 * f) / faceScalePx));
    const zEff = Math.max(0.15, tz - meanMz);
    const tx = ((meanU - cx) * zEff) / f - meanMx;
    const ty = -((meanV - cy) * zEff) / f - meanMy;

    this.headRotMat.set([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    this.translation[0] = tx;
    this.translation[1] = ty;
    this.translation[2] = tz;
  }

  private solveRigidPose(
    landmarks2d: Float32Array,
    f: number,
    cx: number,
    cy: number,
    indices: ArrayLike<number>,
    iterations: number
  ): void {
    const hpX = this.joints[3], hpY = this.joints[4], hpZ = this.joints[5];
    const verts = this.shapedVerts;
    const A = this.poseA;
    const b = this.poseB;
    const x = this.poseX;
    const R = this.headRotMat;

    for (let iter = 0; iter < iterations; iter++) {
      A.fill(0);
      b.fill(0);

      const tx = this.translation[0];
      const ty = this.translation[1];
      const tz = this.translation[2];
      const r0 = R[0], r1 = R[1], r2 = R[2];
      const r3 = R[3], r4 = R[4], r5 = R[5];
      const r6 = R[6], r7 = R[7], r8 = R[8];

      let used = 0;
      for (let idx = 0; idx < indices.length; idx++) {
        const li = indices[idx];
        const w = this.lmWeights[li];
        if (w <= 1e-4) continue;

        const vx = verts[li * 3] - hpX;
        const vy = verts[li * 3 + 1] - hpY;
        const vz = verts[li * 3 + 2] - hpZ;

        const px = r0 * vx + r1 * vy + r2 * vz;
        const py = r3 * vx + r4 * vy + r5 * vz;
        const pz = r6 * vx + r7 * vy + r8 * vz;

        const xc = px + tx;
        const yc = py + ty;
        const zc = tz - pz;
        if (zc < 0.08) continue;

        const invZ = 1 / zc;
        const fInvZ = f * invZ;
        const uPred = cx + fInvZ * xc;
        const vPred = cy - fInvZ * yc;

        const ru = landmarks2d[li * 2] - uPred;
        const rv = landmarks2d[li * 2 + 1] - vPred;

        // Robust Huber weighting against outliers (e.g. extreme yaw occlusions)
        const errNorm = Math.hypot(ru, rv);
        const huber = errNorm > 12 ? 12 / errNorm : 1;
        const wt = w * huber;

        // Analytic Jacobian of (uPred, vPred) wrt [dwx, dwy, dwz, dtx, dty, dtz]
        const du_dz = -fInvZ * xc * invZ;
        const dv_dz = fInvZ * yc * invZ;

        const ju0 = du_dz * -py;
        const ju1 = fInvZ * pz + du_dz * px;
        const ju2 = fInvZ * -py;
        const ju3 = fInvZ;
        const ju4 = 0;
        const ju5 = du_dz;

        const jv0 = -fInvZ * -pz + dv_dz * -py;
        const jv1 = dv_dz * px;
        const jv2 = -fInvZ * px;
        const jv3 = 0;
        const jv4 = -fInvZ;
        const jv5 = dv_dz;

        const ju = [ju0, ju1, ju2, ju3, ju4, ju5];
        const jv = [jv0, jv1, jv2, jv3, jv4, jv5];

        for (let r = 0; r < 6; r++) {
          const jru = ju[r];
          const jrv = jv[r];
          b[r] += wt * (jru * ru + jrv * rv);
          const rowOff = r * 6;
          for (let c = 0; c <= r; c++) {
            A[rowOff + c] += wt * (jru * ju[c] + jrv * jv[c]);
          }
        }
        used++;
      }

      if (used < 8) return;

      // Levenberg-Marquardt damping
      const dampRot = 12.0;
      const dampTrans = 4.0;
      A[0] += dampRot;
      A[7] += dampRot;
      A[14] += dampRot;
      A[21] += dampTrans;
      A[28] += dampTrans;
      A[35] += dampTrans;

      if (!solveSpdCholesky(A, b, x, 6)) return;

      // Clamp per-step rotation update for stability
      const dwNorm = Math.hypot(x[0], x[1], x[2]);
      const stepScale = dwNorm > 0.35 ? 0.35 / dwNorm : 1.0;

      rotVecToMat3(x[0] * stepScale, x[1] * stepScale, x[2] * stepScale, this.deltaRotMat);
      mulMat3(this.deltaRotMat, R, this.tmpMat);
      R.set(this.tmpMat);
      orthonormalizeMat3(R);

      this.translation[0] += Math.max(-0.15, Math.min(0.15, x[3]));
      this.translation[1] += Math.max(-0.15, Math.min(0.15, x[4]));
      this.translation[2] = Math.max(0.18, Math.min(3.5, this.translation[2] + Math.max(-0.15, Math.min(0.15, x[5]))));

      if (dwNorm < 1e-4 && Math.hypot(x[3], x[4], x[5]) < 1e-4) break;
    }
  }

  private updateIdentityOnline(
    landmarks2d: Float32Array,
    f: number,
    cx: number,
    cy: number,
    lrOverride?: number
  ): void {
    const kId = this.model.kIdentity;
    const lmStride = this.model.numLandmarks * 3;
    const basis = this.model.identityBasis;
    const faceIdx = this.model.faceLandmarks;
    const hpX = this.joints[3], hpY = this.joints[4], hpZ = this.joints[5];
    const R = this.headRotMat;
    const tx = this.translation[0], ty = this.translation[1], tz = this.translation[2];

    const A = this.matA;
    const b = this.vecB;
    const x = this.vecX;

    // Clear kId x kId
    A.fill(0, 0, kId * kId);
    b.fill(0, 0, kId);

    const ju = new Float64Array(kId);
    const jv = new Float64Array(kId);

    for (let i = 0; i < faceIdx.length; i++) {
      const li = faceIdx[i];
      const w = this.lmWeights[li];
      if (w <= 1e-4) continue;

      const vx = this.shapedVerts[li * 3] - hpX;
      const vy = this.shapedVerts[li * 3 + 1] - hpY;
      const vz = this.shapedVerts[li * 3 + 2] - hpZ;

      const px = R[0] * vx + R[1] * vy + R[2] * vz;
      const py = R[3] * vx + R[4] * vy + R[5] * vz;
      const pz = R[6] * vx + R[7] * vy + R[8] * vz;

      const xc = px + tx;
      const yc = py + ty;
      const zc = tz - pz;
      if (zc < 0.08) continue;

      const invZ = 1 / zc;
      const fInvZ = f * invZ;
      const ru = landmarks2d[li * 2] - (cx + fInvZ * xc);
      const rv = landmarks2d[li * 2 + 1] - (cy - fInvZ * yc);

      // Projection gradient w.r.t. local vertex delta (dx, dy, dz)
      const du_dxc = fInvZ;
      const du_dzc = -fInvZ * xc * invZ;
      const dv_dyc = -fInvZ;
      const dv_dzc = fInvZ * yc * invZ;

      const gux = du_dxc * R[0] - du_dzc * R[6];
      const guy = du_dxc * R[1] - du_dzc * R[7];
      const guz = du_dxc * R[2] - du_dzc * R[8];

      const gvx = dv_dyc * R[3] - dv_dzc * R[6];
      const gvy = dv_dyc * R[4] - dv_dzc * R[7];
      const gvz = dv_dyc * R[5] - dv_dzc * R[8];

      const vOff = li * 3;
      for (let k = 0; k < kId; k++) {
        const bo = k * lmStride + vOff;
        const bx = basis[bo], by = basis[bo + 1], bz = basis[bo + 2];
        ju[k] = gux * bx + guy * by + guz * bz;
        jv[k] = gvx * bx + gvy * by + gvz * bz;
      }

      for (let r = 0; r < kId; r++) {
        const jru = ju[r];
        const jrv = jv[r];
        b[r] += w * (jru * ru + jrv * rv);
        const rowOff = r * kId;
        for (let c = 0; c <= r; c++) {
          A[rowOff + c] += w * (jru * ju[c] + jrv * jv[c]);
        }
      }
    }

    // Strong Gaussian prior so identity never absorbs transient expressions
    const priorLambda = 40.0;
    for (let k = 0; k < kId; k++) {
      A[k * kId + k] += priorLambda;
      b[k] -= priorLambda * this.identity[k];
    }

    if (!solveSpdCholesky(A, b, x, kId)) return;

    // Gentle EMA step toward solved identity
    const lr = lrOverride ?? (this.identityFrames < 10 ? 0.25 : 0.08);
    for (let k = 0; k < kId; k++) {
      const next = this.identity[k] + lr * x[k];
      this.identity[k] = next < -3.0 ? -3.0 : next > 3.0 ? 3.0 : next;
    }
  }

  private solveRegionalExpressions(
    landmarks2d: Float32Array,
    f: number,
    cx: number,
    cy: number,
    temporalLambda: number,
    sweeps: number
  ): void {
    const lmStride = this.model.numLandmarks * 3;
    const basis = this.model.expressionBasis;
    const hpX = this.joints[3], hpY = this.joints[4], hpZ = this.joints[5];
    const R = this.headRotMat;
    const tx = this.translation[0], ty = this.translation[1], tz = this.translation[2];

    const A = this.matA;
    const b = this.vecB;
    const x = this.vecX;
    const ju = new Float64Array(64);
    const jv = new Float64Array(64);

    for (let sweep = 0; sweep < sweeps; sweep++) {
      for (let bi = 0; bi < this.model.regionBlocks.length; bi++) {
        const block = this.model.regionBlocks[bi];
        const dim = block.count;
        const start = block.start;
        const activeLm = block.activeLandmarks;
        const isTongue = block.name === 'tongue';

        A.fill(0, 0, dim * dim);
        b.fill(0, 0, dim);

        for (let i = 0; i < activeLm.length; i++) {
          const li = activeLm[i];
          const w = this.lmWeights[li];
          if (w <= 1e-4) continue;

          const vx = this.shapedVerts[li * 3] - hpX;
          const vy = this.shapedVerts[li * 3 + 1] - hpY;
          const vz = this.shapedVerts[li * 3 + 2] - hpZ;

          const px = R[0] * vx + R[1] * vy + R[2] * vz;
          const py = R[3] * vx + R[4] * vy + R[5] * vz;
          const pz = R[6] * vx + R[7] * vy + R[8] * vz;

          const xc = px + tx;
          const yc = py + ty;
          const zc = tz - pz;
          if (zc < 0.08) continue;

          const invZ = 1 / zc;
          const fInvZ = f * invZ;
          const ru = landmarks2d[li * 2] - (cx + fInvZ * xc);
          const rv = landmarks2d[li * 2 + 1] - (cy - fInvZ * yc);

          const err = Math.hypot(ru, rv);
          const huber = err > 14 ? 14 / err : 1;
          const wt = w * huber;

          const du_dxc = fInvZ;
          const du_dzc = -fInvZ * xc * invZ;
          const dv_dyc = -fInvZ;
          const dv_dzc = fInvZ * yc * invZ;

          const gux = du_dxc * R[0] - du_dzc * R[6];
          const guy = du_dxc * R[1] - du_dzc * R[7];
          const guz = du_dxc * R[2] - du_dzc * R[8];

          const gvx = dv_dyc * R[3] - dv_dzc * R[6];
          const gvy = dv_dyc * R[4] - dv_dzc * R[7];
          const gvz = dv_dyc * R[5] - dv_dzc * R[8];

          const vOff = li * 3;
          for (let k = 0; k < dim; k++) {
            const bo = (start + k) * lmStride + vOff;
            const bx = basis[bo], by = basis[bo + 1], bz = basis[bo + 2];
            ju[k] = gux * bx + guy * by + guz * bz;
            jv[k] = gvx * bx + gvy * by + gvz * bz;
          }

          for (let r = 0; r < dim; r++) {
            const jru = ju[r];
            const jrv = jv[r];
            b[r] += wt * (jru * ru + jrv * rv);
            const rowOff = r * dim;
            for (let c = 0; c <= r; c++) {
              A[rowOff + c] += wt * (jru * ju[c] + jrv * jv[c]);
            }
          }
        }

        // Standard-normal PCA prior + temporal smoothness prior
        // Slightly stronger prior on tongue to prevent phantom tongue when mouth is shut
        const priorLambda = isTongue ? 4.5 : 2.2;
        const tempL = isTongue ? temporalLambda * 1.5 : temporalLambda;

        for (let k = 0; k < dim; k++) {
          const cur = this.activeExp[start + k];
          const prev = this.prevActiveExp[start + k];
          A[k * dim + k] += priorLambda + tempL;
          b[k] -= priorLambda * cur + tempL * (cur - prev);
        }

        if (!solveSpdCholesky(A, b, x, dim)) continue;

        for (let k = 0; k < dim; k++) {
          const prior = this.activeExp[start + k];
          const updated = prior + x[k];
          this.activeExp[start + k] = updated < -4.5 ? -4.5 : updated > 4.5 ? 4.5 : updated;
          // The lower-face basis also moves all 66 tongue landmarks. Update
          // their residuals before solving the tongue block in this sweep,
          // so jaw motion isn't fitted a second time as tongue motion.
          if (block.name === 'lower_face_region') {
            const delta = this.activeExp[start + k] - prior;
            const offset = (start + k) * lmStride;
            const tongue = this.model.meta.landmarkGroups.tongue;
            for (let t = 0; t < tongue.length; t++) {
              const v = tongue[t] * 3;
              this.shapedVerts[v] += delta * basis[offset + v];
              this.shapedVerts[v + 1] += delta * basis[offset + v + 1];
              this.shapedVerts[v + 2] += delta * basis[offset + v + 2];
            }
          }
        }
      }

      if (sweep + 1 < sweeps) {
        this.rebuildShapedGeometry();
      }
    }
  }

  private solveEyeGaze(
    landmarks2d: Float32Array,
    f: number,
    cx: number,
    cy: number,
    eyeLmIndices: number[],
    socketIndices: number[],
    jointIdx: number,
    eyeRotVec: Float32Array,
    smoothness: number
  ): void {
    const hpX = this.joints[3], hpY = this.joints[4], hpZ = this.joints[5];
    const ejX = this.joints[jointIdx * 3];
    const ejY = this.joints[jointIdx * 3 + 1];
    const ejZ = this.joints[jointIdx * 3 + 2];
    const exRel = ejX - hpX;
    const eyRel = ejY - hpY;
    const ezRel = ejZ - hpZ;

    const R = this.headRotMat;
    const tx = this.translation[0], ty = this.translation[1], tz = this.translation[2];

    // Measure local 2D eye-socket alignment residual from surrounding rigid skin
    // landmarks so a small head/socket misalignment never tilts the eyeball.
    let socketDu = 0;
    let socketDv = 0;
    let socketW = 0;
    for (let i = 0; i < socketIndices.length; i++) {
      const li = socketIndices[i];
      const w = this.lmWeights[li];
      if (w <= 1e-4) continue;
      const vx = this.shapedVerts[li * 3] - hpX;
      const vy = this.shapedVerts[li * 3 + 1] - hpY;
      const vz = this.shapedVerts[li * 3 + 2] - hpZ;
      const px = R[0] * vx + R[1] * vy + R[2] * vz;
      const py = R[3] * vx + R[4] * vy + R[5] * vz;
      const pz = R[6] * vx + R[7] * vy + R[8] * vz;
      const zc = tz - pz;
      if (zc < 0.08) continue;
      const fInvZ = f / zc;
      socketDu += w * (landmarks2d[li * 2] - (cx + fInvZ * (px + tx)));
      socketDv += w * (landmarks2d[li * 2 + 1] - (cy - fInvZ * (py + ty)));
      socketW += w;
    }
    if (socketW > 0) {
      socketDu /= socketW;
      socketDv /= socketW;
    }

    const prevRx = eyeRotVec[0];
    const prevRy = eyeRotVec[1];
    let rx = prevRx;
    let ry = prevRy;

    for (let iter = 0; iter < 4; iter++) {
      rotVecToMat3(rx, ry, 0, this.eyeRotMat);
      const E = this.eyeRotMat;

      let a00 = 14.0 + smoothness * 16.0;
      let a01 = 0.0;
      let a11 = 10.0 + smoothness * 16.0;
      let b0 = -(14.0 * rx + smoothness * 16.0 * (rx - prevRx));
      let b1 = -(10.0 * ry + smoothness * 16.0 * (ry - prevRy));

      let validCount = 0;
      for (let i = 0; i < eyeLmIndices.length; i++) {
        const li = eyeLmIndices[i];
        const w = this.lmWeights[li];
        if (w <= 1e-4) continue;

        // Iris vertex offset from eyeball center in bind pose
        const ox = this.shapedVerts[li * 3] - ejX;
        const oy = this.shapedVerts[li * 3 + 1] - ejY;
        const oz = this.shapedVerts[li * 3 + 2] - ejZ;

        // Rotated around eyeball pivot
        const qx = E[0] * ox + E[1] * oy + E[2] * oz;
        const qy = E[3] * ox + E[4] * oy + E[5] * oz;
        const qz = E[6] * ox + E[7] * oy + E[8] * oz;

        // Back into head-relative coords
        const vx = exRel + qx;
        const vy = eyRel + qy;
        const vz = ezRel + qz;

        const px = R[0] * vx + R[1] * vy + R[2] * vz;
        const py = R[3] * vx + R[4] * vy + R[5] * vz;
        const pz = R[6] * vx + R[7] * vy + R[8] * vz;

        const xc = px + tx;
        const yc = py + ty;
        const zc = tz - pz;
        if (zc < 0.08) continue;

        const invZ = 1 / zc;
        const fInvZ = f * invZ;
        // Compensate for local eye-socket residual
        const ru = landmarks2d[li * 2] - socketDu - (cx + fInvZ * xc);
        const rv = landmarks2d[li * 2 + 1] - socketDv - (cy - fInvZ * yc);

        // Projection gradient wrt head-local delta (dvx, dvy, dvz)
        const du_dxc = fInvZ;
        const du_dzc = -fInvZ * xc * invZ;
        const dv_dyc = -fInvZ;
        const dv_dzc = fInvZ * yc * invZ;

        const gux = du_dxc * R[0] - du_dzc * R[6];
        const guy = du_dxc * R[1] - du_dzc * R[7];
        const guz = du_dxc * R[2] - du_dzc * R[8];
        const gvx = dv_dyc * R[3] - dv_dzc * R[6];
        const gvy = dv_dyc * R[4] - dv_dzc * R[7];
        const gvz = dv_dyc * R[5] - dv_dzc * R[8];

        // dq/drx = e_x × q = (0, -qz, qy); dq/dry = e_y × q = (qz, 0, -qx)
        const ju0 = guy * -qz + guz * qy;
        const ju1 = gux * qz + guz * -qx;
        const jv0 = gvy * -qz + gvz * qy;
        const jv1 = gvx * qz + gvz * -qx;

        a00 += w * (ju0 * ju0 + jv0 * jv0);
        a01 += w * (ju0 * ju1 + jv0 * jv1);
        a11 += w * (ju1 * ju1 + jv1 * jv1);
        b0 += w * (ju0 * ru + jv0 * rv);
        b1 += w * (ju1 * ru + jv1 * rv);
        validCount++;
      }

      if (validCount < 3) break;
      const det = a00 * a11 - a01 * a01;
      if (Math.abs(det) < 1e-10) break;

      const drx = (a11 * b0 - a01 * b1) / det;
      const dry = (-a01 * b0 + a00 * b1) / det;
      rx = Math.max(-MAX_EYE_UP_RAD, Math.min(MAX_EYE_DOWN_RAD, rx + drx));
      ry = Math.max(-MAX_EYE_YAW_RAD, Math.min(MAX_EYE_YAW_RAD, ry + dry));

      if (Math.hypot(drx, dry) < 1e-4) break;
    }

    eyeRotVec[0] = rx;
    eyeRotVec[1] = ry;
    eyeRotVec[2] = 0;
  }

  private rebuildIdentityGeometry(): void {
    const n3 = this.model.numLandmarks * 3;
    const tmpl = this.model.templateVertices;
    const basis = this.model.identityBasis;
    const out = this.neutralVerts;
    out.set(tmpl);

    for (let k = 0; k < this.model.kIdentity; k++) {
      const c = this.identity[k];
      if (Math.abs(c) < 1e-6) continue;
      const off = k * n3;
      for (let i = 0; i < n3; i++) {
        out[i] += c * basis[off + i];
      }
    }

    const j3 = this.model.numJoints * 3;
    this.joints.set(this.model.templateJoints);
    const jBasis = this.model.jointIdentityBasis;
    for (let k = 0; k < this.model.kIdentity; k++) {
      const c = this.identity[k];
      if (Math.abs(c) < 1e-6) continue;
      const off = k * j3;
      for (let i = 0; i < j3; i++) {
        this.joints[i] += c * jBasis[off + i];
      }
    }
  }

  private rebuildShapedGeometry(): void {
    const n3 = this.model.numLandmarks * 3;
    const basis = this.model.expressionBasis;
    const out = this.shapedVerts;
    out.set(this.neutralVerts);

    for (let k = 0; k < this.model.kExpression; k++) {
      const c = this.activeExp[k];
      if (Math.abs(c) < 1e-6) continue;
      const off = k * n3;
      for (let i = 0; i < n3; i++) {
        out[i] += c * basis[off + i];
      }
    }
  }

  private computeReprojectionError(
    landmarks2d: Float32Array,
    f: number,
    cx: number,
    cy: number
  ): number {
    const face = this.model.faceLandmarks;
    const hpX = this.joints[3], hpY = this.joints[4], hpZ = this.joints[5];
    const R = this.headRotMat;
    const tx = this.translation[0], ty = this.translation[1], tz = this.translation[2];
    let sumErr = 0;
    let count = 0;

    for (let i = 0; i < face.length; i++) {
      const li = face[i];
      if (this.lmWeights[li] <= 1e-4) continue;
      const vx = this.shapedVerts[li * 3] - hpX;
      const vy = this.shapedVerts[li * 3 + 1] - hpY;
      const vz = this.shapedVerts[li * 3 + 2] - hpZ;
      const px = R[0] * vx + R[1] * vy + R[2] * vz;
      const py = R[3] * vx + R[4] * vy + R[5] * vz;
      const pz = R[6] * vx + R[7] * vy + R[8] * vz;
      const zc = tz - pz;
      if (zc < 0.08) continue;
      const u = cx + (f * (px + tx)) / zc;
      const v = cy - (f * (py + ty)) / zc;
      sumErr += Math.hypot(landmarks2d[li * 2] - u, landmarks2d[li * 2 + 1] - v);
      count++;
    }
    return count > 0 ? sumErr / count : 0;
  }
}
