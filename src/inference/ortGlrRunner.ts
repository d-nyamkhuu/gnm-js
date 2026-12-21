import * as ort from 'onnxruntime-web/webgpu';

export interface OrtGlrCapabilities {
  crossOriginIsolated: boolean;
  threadCount: number;
  webgpu: boolean;
  shaderF16: boolean;
}

let ortConfigured = false;
let cachedCaps: OrtGlrCapabilities | null = null;

/**
 * Configures ONNX Runtime Web (`ort-wasm-simd-threaded.jsep.wasm` served from
 * same-origin `./wasm/ort/`) and probes WebGPU + `shader-f16` availability.
 *
 * Unlike LiteRT.js threaded WASM, ONNX Runtime Web uses standard WASM SIMD128
 * + pthreads (no `relaxedSimd` required), so multi-threaded WASM works on iOS
 * Safari whenever `crossOriginIsolated` is active.
 */
export async function initOrtRuntime(): Promise<OrtGlrCapabilities> {
  if (!ortConfigured) {
    const coi = Boolean(globalThis.crossOriginIsolated);
    const hw = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 1;
    const threads = coi ? Math.min(4, Math.max(2, hw)) : 1;

    // Resolve absolute URL so Emscripten pthread workers can fetch WASM/MJS on Safari
    ort.env.wasm.wasmPaths = new URL('./wasm/ort/', window.location.href).href;
    ort.env.wasm.numThreads = threads;
    ort.env.wasm.simd = true;
    ort.env.wasm.proxy = false;
    ort.env.logLevel = 'error';
    ortConfigured = true;
  }

  if (cachedCaps) return cachedCaps;

  const coi = Boolean(globalThis.crossOriginIsolated);
  const threadCount = ort.env.wasm.numThreads ?? 1;
  let webgpu = false;
  let shaderF16 = false;

  try {
    const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
    if (gpu) {
      const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (adapter) {
        webgpu = true;
        shaderF16 = adapter.features.has('shader-f16');
      }
    }
  } catch {
    webgpu = false;
    shaderF16 = false;
  }

  cachedCaps = { crossOriginIsolated: coi, threadCount, webgpu, shaderF16 };
  return cachedCaps;
}

export class OrtGlrSession {
  private readonly session: ort.InferenceSession;
  readonly provider: 'webgpu' | 'wasm';
  private readonly inputBuffer = new Float32Array(448 * 448 * 3);

  private constructor(session: ort.InferenceSession, provider: 'webgpu' | 'wasm') {
    this.session = session;
    this.provider = provider;
  }

  static async create(
    onnxBytes: Uint8Array,
    provider: 'webgpu' | 'wasm'
  ): Promise<OrtGlrSession> {
    await initOrtRuntime();
    const options: ort.InferenceSession.SessionOptions = {
      executionProviders: [provider],
      graphOptimizationLevel: 'all',
      enableCpuMemArena: true,
      enableMemPattern: true,
    };
    const session = await ort.InferenceSession.create(onnxBytes, options);
    return new OrtGlrSession(session, provider);
  }

  async run(rgbUint8: Uint8Array): Promise<{ coords: Float32Array; vars: Float32Array }> {
    const f32 = this.inputBuffer;
    for (let i = 0; i < rgbUint8.length; i++) {
      f32[i] = rgbUint8[i];
    }
    const inputTensor = new ort.Tensor('float32', f32, [1, 448, 448, 3]);
    let results: ort.InferenceSession.OnnxValueMapType | null = null;
    try {
      results = await this.session.run({ image: inputTensor });
      const coordTensor = results.landmarks_pixel;
      const varTensor = results.landmarks_variances;
      if (!coordTensor || !varTensor) {
        throw new Error(`Unexpected ORT outputs: ${Object.keys(results).join(', ')}`);
      }
      const rawCoords = (await coordTensor.getData()) as Float32Array;
      const rawVars = (await varTensor.getData()) as Float32Array;
      return {
        coords: new Float32Array(rawCoords),
        vars: new Float32Array(rawVars),
      };
    } finally {
      inputTensor.dispose();
      if (results) {
        for (const val of Object.values(results)) {
          val.dispose();
        }
      }
    }
  }

  dispose(): void {
    void this.session.release();
  }
}
