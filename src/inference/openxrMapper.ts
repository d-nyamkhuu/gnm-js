import { CompiledModel, Tensor } from '@litertjs/core';
import { ActiveAccelerator, compileTfliteModel } from './litertRuntime';

export const GNM_PCA_EXPRESSION_DIM = 383;
export const OPENXR_BLENDSHAPE_COUNT = 68;

/**
 * Browser-side runner for Google's official `gnm-expression-mapper-v4`
 * (2.6 MB MLP TFLite model) mapping 383 GNM v4.0 HEAD PCA expression
 * coefficients to 68 `XR_ANDROID_face_tracking` blendshapes in `[0, 1]`.
 *
 * Runs on LiteRT.js XNNPACK WASM CPU (~0.05–0.2 ms) to avoid GPU readback latency.
 */
export class OpenXRExpressionMapper {
  private readonly model: CompiledModel;
  readonly accelerator: ActiveAccelerator;
  private readonly outputBuffer = new Float32Array(OPENXR_BLENDSHAPE_COUNT);

  private constructor(model: CompiledModel, accelerator: ActiveAccelerator) {
    this.model = model;
    this.accelerator = accelerator;
  }

  static async create(modelBytes: Uint8Array): Promise<OpenXRExpressionMapper> {
    const compiled = await compileTfliteModel(modelBytes, { preferWebGpu: false });
    return new OpenXRExpressionMapper(compiled.model, compiled.accelerator);
  }

  /**
   * Maps full 383-dim PCA expression coefficients to 68 OpenXR blendshapes.
   */
  async map(pcaExpression383: Float32Array): Promise<{ weights: Float32Array; mapMs: number }> {
    const t0 = performance.now();
    const inputTensor = new Tensor(pcaExpression383, [1, GNM_PCA_EXPRESSION_DIM]);
    let outputs: Tensor[] | null = null;

    try {
      outputs = await this.model.run([inputTensor]);
      const outTensor = outputs[0];
      const hostOut =
        outTensor.accelerator === 'wasm' ? outTensor : await outTensor.moveTo('wasm');
      const raw = hostOut.toTypedArray() as Float32Array;

      for (let i = 0; i < OPENXR_BLENDSHAPE_COUNT; i++) {
        const v = raw[i];
        this.outputBuffer[i] = v < 0 ? 0 : v > 1 ? 1 : v;
      }

      if (hostOut !== outTensor) hostOut.delete();
      return { weights: this.outputBuffer, mapMs: performance.now() - t0 };
    } finally {
      if (outputs) {
        for (const t of outputs) {
          if (!t.deleted) t.delete();
        }
      }
      if (!inputTensor.deleted) inputTensor.delete();
    }
  }

  dispose(): void {
    if (!this.model.deleted) {
      this.model.delete();
    }
  }
}
