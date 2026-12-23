import { rotVecToExtrinsicXYZ } from './math3d';

/**
 * Canonical 68 `XR_ANDROID_face_tracking` OpenXR blendshape names in exact
 * `XrFaceParameterIndicesANDROID` order matching `google/GNM`.
 */
export const OPENXR_EXPRESSION_NAMES: readonly string[] = [
  'BrowLowererL',
  'BrowLowererR',
  'CheekPuffL',
  'CheekPuffR',
  'CheekRaiserL',
  'CheekRaiserR',
  'CheekSuckL',
  'CheekSuckR',
  'ChinRaiserB',
  'ChinRaiserT',
  'DimplerL',
  'DimplerR',
  'EyesClosedL',
  'EyesClosedR',
  'EyesLookDownL',
  'EyesLookDownR',
  'EyesLookLeftL',
  'EyesLookLeftR',
  'EyesLookRightL',
  'EyesLookRightR',
  'EyesLookUpL',
  'EyesLookUpR',
  'InnerBrowRaiserL',
  'InnerBrowRaiserR',
  'JawDrop',
  'JawSidewaysLeft',
  'JawSidewaysRight',
  'JawThrust',
  'LidTightenerL',
  'LidTightenerR',
  'LipCornerDepressorL',
  'LipCornerDepressorR',
  'LipCornerPullerL',
  'LipCornerPullerR',
  'LipFunnelerLB',
  'LipFunnelerLT',
  'LipFunnelerRB',
  'LipFunnelerRT',
  'LipPressorL',
  'LipPressorR',
  'LipPuckerL',
  'LipPuckerR',
  'LipStretcherL',
  'LipStretcherR',
  'LipSuckLB',
  'LipSuckLT',
  'LipSuckRB',
  'LipSuckRT',
  'LipTightenerL',
  'LipTightenerR',
  'LipsToward',
  'LowerLipDepressorL',
  'LowerLipDepressorR',
  'MouthLeft',
  'MouthRight',
  'NoseWrinklerL',
  'NoseWrinklerR',
  'OuterBrowRaiserL',
  'OuterBrowRaiserR',
  'UpperLidRaiserL',
  'UpperLidRaiserR',
  'UpperLipRaiserL',
  'UpperLipRaiserR',
  'TongueOut',
  'TongueLeft',
  'TongueRight',
  'TongueUp',
  'TongueDown',
] as const;

export const enum OpenXRIdx {
  EYES_CLOSED_L = 12,
  EYES_CLOSED_R = 13,
  EYES_LOOK_DOWN_L = 14,
  EYES_LOOK_DOWN_R = 15,
  EYES_LOOK_LEFT_L = 16,
  EYES_LOOK_LEFT_R = 17,
  EYES_LOOK_RIGHT_L = 18,
  EYES_LOOK_RIGHT_R = 19,
  EYES_LOOK_UP_L = 20,
  EYES_LOOK_UP_R = 21,
  JAW_DROP = 24,
  LID_TIGHTENER_L = 28,
  LID_TIGHTENER_R = 29,
  LIP_FUNNELER_LB = 34,
  LIP_FUNNELER_RT = 37,
  LIP_PRESSOR_L = 38,
  LIP_PRESSOR_R = 39,
  LIPS_TOWARD = 50,
  LOWER_LIP_DEPRESSOR_L = 51,
  LOWER_LIP_DEPRESSOR_R = 52,
  UPPER_LID_RAISER_L = 59,
  UPPER_LID_RAISER_R = 60,
  UPPER_LIP_RAISER_L = 61,
  UPPER_LIP_RAISER_R = 62,
  TONGUE_OUT = 63,
  TONGUE_LEFT = 64,
  TONGUE_RIGHT = 65,
  TONGUE_UP = 66,
  TONGUE_DOWN = 67,
}

const clamp01 = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v);

/**
 * TypeScript port of Google's `EyeLookConverter` (`eye_look_converter.py`).
 * Populates the 8 `EyesLook*` channels from left/right eyeball axis-angle
 * rotations and reduces `EyesClosed*` when looking down so lids don't double-close.
 */
export function applyEyeLookConverter(
  params: Float32Array,
  leftEyeRotVec: Float32Array,
  rightEyeRotVec: Float32Array
): void {
  const upScale = 1 / ((15 * Math.PI) / 180);
  const downScale = 1 / ((30 * Math.PI) / 180);
  const inScale = 1 / ((30 * Math.PI) / 180);
  const outScale = 1 / ((35 * Math.PI) / 180);
  const eyeCloseCutoff = 0.5;

  const [lx, ly] = rotVecToExtrinsicXYZ(leftEyeRotVec[0], leftEyeRotVec[1], leftEyeRotVec[2]);
  const [rx, ry] = rotVecToExtrinsicXYZ(rightEyeRotVec[0], rightEyeRotVec[1], rightEyeRotVec[2]);

  const dampL = Math.max(
    0,
    1 - Math.max(0, params[OpenXRIdx.EYES_CLOSED_L] - eyeCloseCutoff) / (1 - eyeCloseCutoff)
  );
  params[OpenXRIdx.EYES_LOOK_DOWN_L] = clamp01(lx * downScale * dampL);
  params[OpenXRIdx.EYES_LOOK_UP_L] = clamp01(-lx * upScale * dampL);
  params[OpenXRIdx.EYES_LOOK_LEFT_L] = clamp01(ly * outScale * dampL);
  params[OpenXRIdx.EYES_LOOK_RIGHT_L] = clamp01(-ly * inScale * dampL);
  params[OpenXRIdx.EYES_CLOSED_L] = Math.max(
    0,
    params[OpenXRIdx.EYES_CLOSED_L] - eyeCloseCutoff * params[OpenXRIdx.EYES_LOOK_DOWN_L]
  );

  const dampR = Math.max(
    0,
    1 - Math.max(0, params[OpenXRIdx.EYES_CLOSED_R] - eyeCloseCutoff) / (1 - eyeCloseCutoff)
  );
  params[OpenXRIdx.EYES_LOOK_DOWN_R] = clamp01(rx * downScale * dampR);
  params[OpenXRIdx.EYES_LOOK_UP_R] = clamp01(-rx * upScale * dampR);
  params[OpenXRIdx.EYES_LOOK_LEFT_R] = clamp01(ry * inScale * dampR);
  params[OpenXRIdx.EYES_LOOK_RIGHT_R] = clamp01(-ry * outScale * dampR);
  params[OpenXRIdx.EYES_CLOSED_R] = Math.max(
    0,
    params[OpenXRIdx.EYES_CLOSED_R] - eyeCloseCutoff * params[OpenXRIdx.EYES_LOOK_DOWN_R]
  );
}

/**
 * Stateful frame-by-frame port of Google's OpenXR animation postprocessors
 * (`TonguePostprocessor`, `SelectiveSmoothingPostprocessor`, `EyeWinkPostprocessor`,
 * and `apply_eyelid_wink_calibration`).
 */
export class OpenXRSignalPostprocessor {
  private readonly tongueHistory: number[] = [];
  private prevParams: Float32Array | null = null;
  private readonly smoothed = new Float32Array(68);

  reset(): void {
    this.tongueHistory.length = 0;
    this.prevParams = null;
    this.smoothed.fill(0);
  }

  process(
    rawOpenXr: Float32Array,
    leftEyeRotVec: Float32Array,
    rightEyeRotVec: Float32Array,
    options: { enabled: boolean; smoothingAlpha: number }
  ): Float32Array {
    const out = new Float32Array(rawOpenXr);
    applyEyeLookConverter(out, leftEyeRotVec, rightEyeRotVec);

    if (options.enabled) {
      this.applyTonguePostprocessor(out);
      this.applySelectiveSmoothing(out);
      this.applyEyeWinkCalibration(out);
    }

    // Optional exponential temporal smoothing across all 68 channels
    const alpha = Math.max(0, Math.min(0.85, options.smoothingAlpha));
    if (this.prevParams === null) {
      this.prevParams = out.slice();
      this.smoothed.set(out);
    } else {
      for (let i = 0; i < 68; i++) {
        // Keep blinks responsive (half smoothing on eyes_closed)
        const a = i === OpenXRIdx.EYES_CLOSED_L || i === OpenXRIdx.EYES_CLOSED_R ? alpha * 0.4 : alpha;
        this.smoothed[i] = this.smoothed[i] * a + out[i] * (1 - a);
      }
      this.prevParams.set(out);
    }

    return this.smoothed;
  }

  private applyTonguePostprocessor(out: Float32Array): void {
    this.tongueHistory.push(out[OpenXRIdx.TONGUE_OUT]);
    // A three-frame median rejects single-frame spikes with one frame of
    // delay. Longer windows can discard an entire gesture at low input FPS.
    if (this.tongueHistory.length > 3) this.tongueHistory.shift();
    if (this.tongueHistory.length === 3) {
      const [a, b, c] = this.tongueHistory;
      out[OpenXRIdx.TONGUE_OUT] = Math.max(Math.min(a, b), Math.min(Math.max(a, b), c));
    }

    // Open mouth for tongue up/down to avoid lip collisions
    this.openMouthForTongue(out, OpenXRIdx.TONGUE_DOWN, 0.45, 0.15, 0.3);
    this.openMouthForTongue(out, OpenXRIdx.TONGUE_UP, 0.55, 0.1, 0.25);

    const newTongueOut = Math.min(out[OpenXRIdx.JAW_DROP] / 0.3, out[OpenXRIdx.TONGUE_OUT]);
    const sq = newTongueOut * newTongueOut;
    out[OpenXRIdx.TONGUE_OUT] = clamp01(newTongueOut);
    out[OpenXRIdx.TONGUE_DOWN] = clamp01(Math.min(out[OpenXRIdx.TONGUE_DOWN], sq));
    out[OpenXRIdx.TONGUE_UP] = clamp01(Math.min(out[OpenXRIdx.TONGUE_UP], sq));
    out[OpenXRIdx.LIPS_TOWARD] = clamp01(
      Math.min(out[OpenXRIdx.LIPS_TOWARD], Math.max(0, 1 - newTongueOut / 0.5))
    );
  }

  private openMouthForTongue(
    out: Float32Array,
    idx: number,
    minJawDrop: number,
    lowThresh: number,
    highThresh: number
  ): void {
    if (
      out[OpenXRIdx.JAW_DROP] < minJawDrop &&
      (out[OpenXRIdx.TONGUE_OUT] > lowThresh || out[idx] > lowThresh)
    ) {
      const t = clamp01((Math.max(out[idx], out[OpenXRIdx.TONGUE_OUT]) - lowThresh) / (highThresh - lowThresh));
      out[OpenXRIdx.JAW_DROP] = Math.max(
        out[OpenXRIdx.JAW_DROP],
        t * minJawDrop + (1 - t) * out[OpenXRIdx.JAW_DROP]
      );
    }
  }

  private applySelectiveSmoothing(out: Float32Array): void {
    if (!this.prevParams) return;
    const indices = [OpenXRIdx.JAW_DROP, OpenXRIdx.TONGUE_OUT];
    const maxSmooth = 0.8;
    const momentum = 0.75;

    for (const idx of indices) {
      const curr = out[idx];
      const prev = this.prevParams[idx];
      const t1 = Math.abs(0.5 - curr);
      const t2 = Math.abs(0.5 - prev);
      const t3 = momentum * Math.abs(0.5 - 0.5 * (prev + curr));
      const innerMax = Math.max(t1, t2, t3);
      const clamped = clamp01(2 * innerMax);
      const weight = (1 - clamped) * (1 - clamped);
      const sf = weight * maxSmooth;
      out[idx] = prev * sf + curr * (1 - sf);
    }
  }

  private applyEyeWinkCalibration(out: Float32Array): void {
    const pairs: [number, number][] = [
      [OpenXRIdx.EYES_CLOSED_L, OpenXRIdx.LID_TIGHTENER_L],
      [OpenXRIdx.EYES_CLOSED_R, OpenXRIdx.LID_TIGHTENER_R],
    ];
    for (const [closedIdx, tightIdx] of pairs) {
      const winkSignal = Math.min(1, out[closedIdx] + 0.5 * out[tightIdx]);
      const ramp = clamp01((winkSignal - 0.56) / (0.72 - 0.56));
      const smooth = ramp * ramp * (3 - 2 * ramp);
      out[closedIdx] = clamp01(out[closedIdx] * (1 - smooth) + smooth);
    }
  }
}
