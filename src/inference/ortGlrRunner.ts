import * as ort from 'onnxruntime-web/webgpu';

export type ActiveAccelerator = 'webgpu' | 'wasm';

export interface OrtGlrCapabilities {
  crossOriginIsolated: boolean;
  threadCount: number;
  webgpu: boolean;
  shaderF16: boolean;
  isMobile: boolean;
}

let ortConfigured = false;
let cachedProbe: { webgpu: boolean; shaderF16: boolean; isMobile: boolean } | null = null;

function detectMobileDevice(): boolean {
  if (typeof navigator === 'undefined') return false;
  return /iPhone|iPad|iPod|Android/i.test(navigator.userAgent);
}

async function probeDevice(): Promise<{ webgpu: boolean; shaderF16: boolean; isMobile: boolean }> {
  if (cachedProbe) return cachedProbe;
  const isMobile = detectMobileDevice();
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
  cachedProbe = { webgpu, shaderF16, isMobile };
  return cachedProbe;
}

/**
 * Configures ONNX Runtime Web (`./wasm/ort/`) with mobile-safe memory settings:
 * - When WebGPU is active, keeps `numThreads = 1` so Emscripten does NOT spawn
 *   4 extra ~29 MB WASM pthread workers (~250-350 MB RAM saved on iOS Safari!).
 * - When running on CPU WASM, enables SIMD128 + pthreads (`2T` on mobile, up to
 *   `4T` on desktop) whenever `crossOriginIsolated` is active.
 */
export async function initOrtRuntime(preferWebGpu = true): Promise<OrtGlrCapabilities> {
  const probe = await probeDevice();
  const coi = Boolean(globalThis.crossOriginIsolated);
  const hw = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 1;

  const willUseWebGpu = preferWebGpu && probe.webgpu;
  const targetThreads = willUseWebGpu
    ? 1
    : coi
      ? Math.min(probe.isMobile ? 2 : 4, Math.max(2, hw))
      : 1;

  if (!ortConfigured) {
    // Resolve absolute URL so Emscripten workers can fetch WASM/MJS cleanly on Safari
    ort.env.wasm.wasmPaths = new URL('./wasm/ort/', window.location.href).href;
    ort.env.wasm.numThreads = targetThreads;
    ort.env.wasm.simd = true;
    ort.env.wasm.proxy = false;
    ort.env.logLevel = 'error';
    ortConfigured = true;
  }

  return {
    crossOriginIsolated: coi,
    threadCount: ort.env.wasm.numThreads ?? targetThreads,
    webgpu: probe.webgpu,
    shaderF16: probe.shaderF16,
    isMobile: probe.isMobile,
  };
}

export class OrtGlrSession {
  private readonly session: ort.InferenceSession;
  readonly provider: ActiveAccelerator;
  private readonly inputBuffer = new Float32Array(448 * 448 * 3);
  private readonly outCoords = new Float32Array(729 * 2);
  private readonly outVars = new Float32Array(729);

  private constructor(session: ort.InferenceSession, provider: ActiveAccelerator) {
    this.session = session;
    this.provider = provider;
  }

  static async create(
    onnxBytes: Uint8Array,
    provider: ActiveAccelerator
  ): Promise<OrtGlrSession> {
    await initOrtRuntime(provider === 'webgpu');

    const ep: ort.InferenceSession.ExecutionProviderConfig =
      provider === 'webgpu'
        ? ({
            name: 'webgpu',
            preferredLayout: 'NCHW',
            // Tight exact-size buffer reuse avoids WebKit GPU Process memory growth on iOS Safari
            storageBufferCacheMode: 'simple',
            uniformBufferCacheMode: 'simple',
            defaultBufferCacheMode: 'simple',
          } as ort.InferenceSession.ExecutionProviderConfig)
        : 'wasm';

    const options: ort.InferenceSession.SessionOptions = {
      executionProviders: [ep],
      graphOptimizationLevel: 'all',
      preferredOutputLocation: 'cpu',
      enableCpuMemArena: provider === 'wasm',
      enableMemPattern: provider === 'wasm',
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
      // Pass releaseData=true so any GPU staging buffer is immediately freed
      const rawCoords = (await coordTensor.getData(true)) as Float32Array;
      const rawVars = (await varTensor.getData(true)) as Float32Array;
      this.outCoords.set(rawCoords.subarray(0, this.outCoords.length));
      this.outVars.set(rawVars.subarray(0, this.outVars.length));
      return {
        coords: this.outCoords,
        vars: this.outVars,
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
