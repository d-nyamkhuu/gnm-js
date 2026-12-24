import { OPENXR_EXPRESSION_NAMES, OpenXRIdx, applyEyeLookConverter } from '../gnm/openxrPostprocess';

export interface ManualRigState {
  weights: Float32Array;
  headRotVec: Float32Array;
  leftEyeRotVec: Float32Array;
  rightEyeRotVec: Float32Array;
}

const PRESETS: Record<string, Partial<Record<string, number>>> = {
  neutral: {},
  smile: {
    LipCornerPullerL: 0.85,
    LipCornerPullerR: 0.85,
    CheekRaiserL: 0.62,
    CheekRaiserR: 0.62,
    DimplerL: 0.35,
    DimplerR: 0.35,
    JawDrop: 0.14,
    UpperLipRaiserL: 0.2,
    UpperLipRaiserR: 0.2,
  },
  surprise: {
    InnerBrowRaiserL: 0.85,
    InnerBrowRaiserR: 0.85,
    OuterBrowRaiserL: 0.85,
    OuterBrowRaiserR: 0.85,
    UpperLidRaiserL: 0.72,
    UpperLidRaiserR: 0.72,
    JawDrop: 0.68,
    LipFunnelerLB: 0.35,
    LipFunnelerLT: 0.35,
    LipFunnelerRB: 0.35,
    LipFunnelerRT: 0.35,
  },
  wink: {
    EyesClosedL: 1.0,
    LidTightenerL: 0.45,
    CheekRaiserL: 0.55,
    LipCornerPullerL: 0.65,
    LipCornerPullerR: 0.28,
    OuterBrowRaiserR: 0.45,
  },
  tongue: {
    JawDrop: 0.55,
    TongueOut: 0.95,
    TongueDown: 0.35,
    LipCornerPullerL: 0.3,
    LipCornerPullerR: 0.3,
    OuterBrowRaiserL: 0.35,
    OuterBrowRaiserR: 0.35,
  },
  frown: {
    BrowLowererL: 0.85,
    BrowLowererR: 0.85,
    NoseWrinklerL: 0.4,
    NoseWrinklerR: 0.4,
    LipCornerDepressorL: 0.72,
    LipCornerDepressorR: 0.72,
    ChinRaiserB: 0.45,
    LipPressorL: 0.35,
    LipPressorR: 0.35,
  },
};

const NAME_TO_IDX = new Map(OPENXR_EXPRESSION_NAMES.map((n, i) => [n, i]));

/**
 * Manages the manual 68-channel OpenXR blendshape & head/eye pose sliders and presets,
 * and optionally mirrors live-tracked weights back into the UI when the drawer is open.
 */
export class OpenXRRigControls {
  readonly state: ManualRigState = {
    weights: new Float32Array(68),
    headRotVec: new Float32Array(3),
    leftEyeRotVec: new Float32Array(3),
    rightEyeRotVec: new Float32Array(3),
  };

  private readonly sliders: HTMLInputElement[] = [];
  private readonly valueLabels: HTMLSpanElement[] = [];
  private readonly items: HTMLDivElement[] = [];

  private readonly headYawInput: HTMLInputElement;
  private readonly headPitchInput: HTMLInputElement;
  private readonly headRollInput: HTMLInputElement;
  private readonly eyeYawInput: HTMLInputElement;
  private readonly eyePitchInput: HTMLInputElement;

  private readonly headYawVal: HTMLElement;
  private readonly headPitchVal: HTMLElement;
  private readonly headRollVal: HTMLElement;
  private readonly eyeYawVal: HTMLElement;
  private readonly eyePitchVal: HTMLElement;

  constructor(private readonly onManualEdit: (state: ManualRigState) => void) {
    const container = document.getElementById('blendshape-sliders')!;
    const filterInput = document.getElementById('input-blendshape-filter') as HTMLInputElement;

    this.headYawInput = document.getElementById('rng-head-yaw') as HTMLInputElement;
    this.headPitchInput = document.getElementById('rng-head-pitch') as HTMLInputElement;
    this.headRollInput = document.getElementById('rng-head-roll') as HTMLInputElement;
    this.eyeYawInput = document.getElementById('rng-eye-yaw') as HTMLInputElement;
    this.eyePitchInput = document.getElementById('rng-eye-pitch') as HTMLInputElement;

    this.headYawVal = document.getElementById('val-head-yaw')!;
    this.headPitchVal = document.getElementById('val-head-pitch')!;
    this.headRollVal = document.getElementById('val-head-roll')!;
    this.eyeYawVal = document.getElementById('val-eye-yaw')!;
    this.eyePitchVal = document.getElementById('val-eye-pitch')!;

    // Build 68 OpenXR blendshape sliders
    const frag = document.createDocumentFragment();
    for (let i = 0; i < 68; i++) {
      const name = OPENXR_EXPRESSION_NAMES[i];
      const item = document.createElement('div');
      item.className = 'blendshape-item slider-row';
      item.dataset.name = name.toLowerCase();

      const meta = document.createElement('div');
      meta.className = 'slider-meta';

      const label = document.createElement('span');
      label.textContent = name;

      const val = document.createElement('span');
      val.className = 'mono-stat';
      val.textContent = '0.00';

      const input = document.createElement('input');
      input.type = 'range';
      input.min = '0';
      input.max = '1';
      input.step = '0.01';
      input.value = '0';
      input.id = `bs-${name}`;
      input.addEventListener('input', () => {
        const v = Number(input.value);
        this.state.weights[i] = v;
        // Individual gaze channels supersede the paired eye controls.
        if (i >= OpenXRIdx.EYES_LOOK_DOWN_L && i <= OpenXRIdx.EYES_LOOK_UP_R) {
          this.clearEyeRotation();
        }
        val.textContent = v.toFixed(2);
        this.onManualEdit(this.state);
      });

      meta.append(label, val);
      item.append(meta, input);
      frag.appendChild(item);

      this.sliders.push(input);
      this.valueLabels.push(val);
      this.items.push(item);
    }
    container.appendChild(frag);

    filterInput.addEventListener('input', () => {
      const q = filterInput.value.trim().toLowerCase();
      for (let i = 0; i < this.items.length; i++) {
        this.items[i].classList.toggle(
          'filtered-out',
          q.length > 0 && !this.items[i].dataset.name!.includes(q)
        );
      }
    });

    const onPoseInput = (event: Event) => {
      const deg2rad = Math.PI / 180;
      const hy = Number(this.headYawInput.value);
      const hp = Number(this.headPitchInput.value);
      const hr = Number(this.headRollInput.value);
      const ey = Number(this.eyeYawInput.value);
      const ep = Number(this.eyePitchInput.value);

      this.headYawVal.textContent = `${hy}°`;
      this.headPitchVal.textContent = `${hp}°`;
      this.headRollVal.textContent = `${hr}°`;
      this.eyeYawVal.textContent = `${ey}°`;
      this.eyePitchVal.textContent = `${ep}°`;

      this.state.headRotVec[0] = hp * deg2rad;
      this.state.headRotVec[1] = hy * deg2rad;
      this.state.headRotVec[2] = hr * deg2rad;

      if (event.target !== this.eyeYawInput && event.target !== this.eyePitchInput) {
        this.onManualEdit(this.state);
        return;
      }

      this.state.leftEyeRotVec[0] = ep * deg2rad;
      this.state.leftEyeRotVec[1] = ey * deg2rad;
      this.state.leftEyeRotVec[2] = 0;
      this.state.rightEyeRotVec[0] = ep * deg2rad;
      this.state.rightEyeRotVec[1] = ey * deg2rad;
      this.state.rightEyeRotVec[2] = 0;

      // Use the same angular ranges as GNM without changing manual blinks.
      const gaze = new Float32Array(68);
      applyEyeLookConverter(gaze, this.state.leftEyeRotVec, this.state.rightEyeRotVec);
      const start = OpenXRIdx.EYES_LOOK_DOWN_L;
      this.state.weights.set(gaze.subarray(start, OpenXRIdx.EYES_LOOK_UP_R + 1), start);
      this.syncSlidersFromWeights(this.state.weights);
      this.onManualEdit(this.state);
    };

    for (const el of [
      this.headYawInput,
      this.headPitchInput,
      this.headRollInput,
      this.eyeYawInput,
      this.eyePitchInput,
    ]) {
      el.addEventListener('input', onPoseInput);
    }

    document.querySelectorAll<HTMLButtonElement>('.preset-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const key = btn.dataset.preset ?? 'neutral';
        this.applyPreset(key);
      });
    });

    document.getElementById('btn-reset-rig')?.addEventListener('click', () => {
      this.resetAll();
    });
  }

  private clearEyeRotation(): void {
    this.state.leftEyeRotVec.fill(0);
    this.state.rightEyeRotVec.fill(0);
    this.eyeYawInput.value = this.eyePitchInput.value = '0';
    this.eyeYawVal.textContent = this.eyePitchVal.textContent = '0°';
  }

  applyPreset(presetName: string): void {
    this.clearEyeRotation();
    const preset = PRESETS[presetName] ?? {};
    this.state.weights.fill(0);
    for (const [name, val] of Object.entries(preset)) {
      const idx = NAME_TO_IDX.get(name);
      if (idx !== undefined && val !== undefined) {
        this.state.weights[idx] = val;
      }
    }
    this.syncSlidersFromWeights(this.state.weights);
    this.onManualEdit(this.state);
  }

  resetAll(): void {
    this.state.weights.fill(0);
    this.state.headRotVec.fill(0);
    this.clearEyeRotation();

    this.headYawInput.value = '0';
    this.headPitchInput.value = '0';
    this.headRollInput.value = '0';
    this.headYawVal.textContent = '0°';
    this.headPitchVal.textContent = '0°';
    this.headRollVal.textContent = '0°';

    this.syncSlidersFromWeights(this.state.weights);
    this.onManualEdit(this.state);
  }

  /** Follows live tracking, so that a manual edit continues from the current pose. */
  syncFromTracking(pose: ManualRigState): void {
    this.state.weights.set(pose.weights);
    this.state.headRotVec.set(pose.headRotVec);
    this.state.leftEyeRotVec.set(pose.leftEyeRotVec);
    this.state.rightEyeRotVec.set(pose.rightEyeRotVec);
  }

  /** Shows the current state in all sliders. */
  refreshUi(): void {
    const { weights, headRotVec, leftEyeRotVec, rightEyeRotVec } = this.state;
    this.syncSlidersFromWeights(weights);
    const show = (input: HTMLInputElement, label: HTMLElement, rad: number) => {
      input.value = String(Math.round((rad * 180) / Math.PI));
      label.textContent = `${input.value}°`;
    };
    show(this.headPitchInput, this.headPitchVal, headRotVec[0]);
    show(this.headYawInput, this.headYawVal, headRotVec[1]);
    show(this.headRollInput, this.headRollVal, headRotVec[2]);
    show(this.eyePitchInput, this.eyePitchVal, 0.5 * (leftEyeRotVec[0] + rightEyeRotVec[0]));
    show(this.eyeYawInput, this.eyeYawVal, 0.5 * (leftEyeRotVec[1] + rightEyeRotVec[1]));
  }

  private syncSlidersFromWeights(weights: Float32Array): void {
    for (let i = 0; i < 68; i++) {
      const v = weights[i];
      this.sliders[i].value = v.toFixed(2);
      this.valueLabels[i].textContent = v.toFixed(2);
    }
  }
}
