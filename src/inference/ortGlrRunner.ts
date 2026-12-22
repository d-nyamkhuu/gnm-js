import type * as OrtTypes from 'onnxruntime-web/webgpu';
import { GpuRgbaNormalizer } from './gpuVideoCrop';
import { getLoadedOrtVariant, loadOrtModule, type OrtModule } from './ortLoader';

export type ActiveAccelerator = 'webgpu' | 'wasm';

export interface OrtGlrCapabilities {
  crossOriginIsolated: boolean;
  jspi: boolean;
  threadCount: number;
  webgpu: boolean;
  shaderF16: boolean;
  isMobile: boolean;
}

const GLR_SIZE = 448;
const GLR_LANDMARKS = 729;
const COORDS_BYTES = GLR_LANDMARKS * 2 * 4; // 5,832 bytes
const VARS_BYTES = GLR_LANDMARKS * 1 * 4; // 2,916 bytes

let ortBaseConfigured = false;
let cachedProbe: { webgpu: boolean; shaderF16: boolean; isMobile: boolean; isIos: boolean } | null = null;

function detectPlatform(): { isMobile: boolean; isIos: boolean } {
  if (typeof navigator === 'undefined') return { isMobile: false, isIos: false };
  const isIos =
    /iPhone|iPad|iPod/i.test(navigator.userAgent) ||
    (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  const isMobile = isIos || /Android/i.test(navigator.userAgent);
  return { isMobile, isIos };
}

async function probeDevice(): Promise<{
  webgpu: boolean;
  shaderF16: boolean;
  isMobile: boolean;
  isIos: boolean;
}> {
  if (cachedProbe) return cachedProbe;
  const { isMobile, isIos } = detectPlatform();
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
  cachedProbe = { webgpu, shaderF16, isMobile, isIos };
  return cachedProbe;
}

/**
 * Configures ONNX Runtime Web (`./wasm/ort/`) fairly for every platform:
 * - Prefers `onnxruntime-web/jspi` on browsers with WebAssembly JSPI (Chrome 137+,
 *   Safari 27+, Firefox 153+) and falls back cleanly to Asyncify elsewhere.
 * - Uses 1 WASM thread only while running WebGPU (avoids idle worker overhead), and
 *   always restores full multi-threaded SIMD WASM when falling back to CPU:
 *   up to 8 threads on Windows/macOS/Linux desktop, 4 on Android, 2 on iOS.
 */
export async function initOrtRuntime(
  preferWebGpu = true,
  wasmBaseUrl?: string
): Promise<OrtGlrCapabilities> {
  const [ort, probe] = await Promise.all([loadOrtModule(), probeDevice()]);
  const coi = Boolean(globalThis.crossOriginIsolated);
  const hw = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 1;

  const willUseWebGpu = preferWebGpu && probe.webgpu;
  const maxThreads = probe.isIos ? 2 : probe.isMobile ? 4 : 8;
  const targetThreads = willUseWebGpu
    ? 1
    : coi
      ? Math.min(maxThreads, Math.max(2, hw))
      : 1;

  if (!ortBaseConfigured) {
    ort.env.wasm.wasmPaths = wasmBaseUrl
      ? wasmBaseUrl.endsWith('/')
        ? wasmBaseUrl
        : `${wasmBaseUrl}/`
      : new URL('./wasm/ort/', window.location.href).href;
    ort.env.wasm.simd = true;
    ort.env.wasm.proxy = false;
    ort.env.logLevel = 'error';
    ortBaseConfigured = true;
  } else if (wasmBaseUrl) {
    ort.env.wasm.wasmPaths = wasmBaseUrl.endsWith('/') ? wasmBaseUrl : `${wasmBaseUrl}/`;
  }
  // Always update numThreads so falling back from WebGPU -> WASM never gets stuck at 1 thread!
  ort.env.wasm.numThreads = targetThreads;

  return {
    crossOriginIsolated: coi,
    jspi: getLoadedOrtVariant() === 'jspi',
    threadCount: ort.env.wasm.numThreads ?? targetThreads,
    webgpu: probe.webgpu,
    shaderF16: probe.shaderF16,
    isMobile: probe.isMobile,
  };
}

/**
 * Decodes GLR v4 raw warped coordinates (`t_880`) and raw log-variances (`t_879`)
 * into ROI pixel coordinates `[0..447]` and pixel^2 variances.
 */
function decodeGlrRawOutputs(
  rawCoords: Float32Array,
  rawLogVars: Float32Array,
  outCoords: Float32Array,
  outVars: Float32Array
): void {
  const n2 = GLR_LANDMARKS * 2;
  for (let i = 0; i < n2; i++) {
    const x = rawCoords[i];
    const ax = x < 0 ? -x : x;
    let unwarp: number;
    if (ax <= 1.0) {
      unwarp = x;
    } else {
      const clamped = ax < 1.9999999 ? ax : 1.9999999;
      const sgn = x > 0 ? 1.0 : x < 0 ? -1.0 : 0.0;
      unwarp = sgn / (2.0 - clamped);
    }
    outCoords[i] = (unwarp + 1.0) * 223.5;
  }
  for (let i = 0; i < GLR_LANDMARKS; i++) {
    outVars[i] = Math.exp(rawLogVars[i]) * 50176.0;
  }
}

export class OrtGlrSession {
  private readonly ort: OrtModule;
  private readonly session: OrtTypes.InferenceSession;
  readonly provider: ActiveAccelerator;
  readonly graphCaptureEnabled: boolean;
  readonly inputSize: number;
  private readonly gpuDevice: GPUDevice | null;
  private readonly rgbaNormalizer: GpuRgbaNormalizer | null;

  private readonly inputGpuBuf: GPUBuffer | null;
  private readonly outCoordsGpuBuf: GPUBuffer | null;
  private readonly outVarsGpuBuf: GPUBuffer | null;
  private readonly readCoordsBuf: GPUBuffer | null;
  private readonly readVarsBuf: GPUBuffer | null;
  private readonly inputGpuTensor: OrtTypes.Tensor | null;
  private readonly outCoordsGpuTensor: OrtTypes.Tensor | null;
  private readonly outVarsGpuTensor: OrtTypes.Tensor | null;

  private readonly outCoords = new Float32Array(GLR_LANDMARKS * 2);
  private readonly outVars = new Float32Array(GLR_LANDMARKS);
  private usedGpuNorm = false;
  private inFlight: Promise<unknown> = Promise.resolve();

  private constructor(
    ort: OrtModule,
    session: OrtTypes.InferenceSession,
    provider: ActiveAccelerator,
    graphCaptureEnabled: boolean,
    gpuDevice: GPUDevice | null,
    inputSize: number
  ) {
    this.ort = ort;
    this.session = session;
    this.provider = provider;
    this.graphCaptureEnabled = graphCaptureEnabled;
    this.gpuDevice = gpuDevice;
    this.inputSize = inputSize;

    const inputLen = 3 * inputSize * inputSize;

    if (provider === 'webgpu' && gpuDevice) {
      let norm: GpuRgbaNormalizer | null = null;
      try {
        norm = new GpuRgbaNormalizer(gpuDevice, inputSize);
      } catch (err) {
        console.warn('[GLR] GpuRgbaNormalizer init failed, falling back to CPU norm:', err);
      }
      this.rgbaNormalizer = norm;

      this.inputGpuBuf = gpuDevice.createBuffer({
        size: inputLen * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      this.inputGpuTensor = ort.Tensor.fromGpuBuffer(this.inputGpuBuf, {
        dataType: 'float32',
        dims: [1, inputSize, inputSize, 3],
      });

      if (graphCaptureEnabled) {
        this.outCoordsGpuBuf = gpuDevice.createBuffer({
          size: COORDS_BYTES,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        });
        this.outVarsGpuBuf = gpuDevice.createBuffer({
          size: VARS_BYTES,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        });
        this.readCoordsBuf = gpuDevice.createBuffer({
          size: COORDS_BYTES,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        this.readVarsBuf = gpuDevice.createBuffer({
          size: VARS_BYTES,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        this.outCoordsGpuTensor = ort.Tensor.fromGpuBuffer(this.outCoordsGpuBuf, {
          dataType: 'float32',
          dims: [1, GLR_LANDMARKS, 2],
        });
        this.outVarsGpuTensor = ort.Tensor.fromGpuBuffer(this.outVarsGpuBuf, {
          dataType: 'float32',
          dims: [1, GLR_LANDMARKS, 1],
        });
      } else {
        this.outCoordsGpuBuf = null;
        this.outVarsGpuBuf = null;
        this.readCoordsBuf = null;
        this.readVarsBuf = null;
        this.outCoordsGpuTensor = null;
        this.outVarsGpuTensor = null;
      }
    } else {
      this.rgbaNormalizer = null;
      this.inputGpuBuf = null;
      this.outCoordsGpuBuf = null;
      this.outVarsGpuBuf = null;
      this.readCoordsBuf = null;
      this.readVarsBuf = null;
      this.inputGpuTensor = null;
      this.outCoordsGpuTensor = null;
      this.outVarsGpuTensor = null;
    }
  }

  get gpuNormActive(): boolean {
    return this.usedGpuNorm;
  }

  static async create(
    onnxBytes: Uint8Array,
    provider: ActiveAccelerator,
    enableGraphCapture = false,
    wasmBaseUrl?: string
  ): Promise<OrtGlrSession> {
    await initOrtRuntime(provider === 'webgpu', wasmBaseUrl);
    const ort = await loadOrtModule();

    const probe = await probeDevice();
    // `preferredLayout: 'NHWC'` unlocks ORT WebGPU's `NhwcFusedConv` + `conv2d_mm`
    // tiled vec4 shaders. Keep default fast bucketed buffer caching on Windows/macOS/Linux/Android,
    // and use `'simple'` only on iOS Safari to prevent Jetsam OOM.
    const ep: OrtTypes.InferenceSession.ExecutionProviderConfig =
      provider === 'webgpu'
        ? ({
            name: 'webgpu',
            preferredLayout: 'NHWC',
            enableMatmulFp32Accumulation: !probe.shaderF16,
            validationMode: 'disabled',
            ...(probe.isIos
              ? {
                  storageBufferCacheMode: 'simple',
                  uniformBufferCacheMode: 'simple',
                  defaultBufferCacheMode: 'simple',
                }
              : {}),
          } as OrtTypes.InferenceSession.ExecutionProviderConfig)
        : 'wasm';

    const options: OrtTypes.InferenceSession.SessionOptions = {
      executionProviders: [ep],
      graphOptimizationLevel: 'all',
      enableGraphCapture: provider === 'webgpu' && enableGraphCapture,
      preferredOutputLocation: provider === 'webgpu' && enableGraphCapture ? 'gpu-buffer' : 'cpu',
      enableCpuMemArena: provider === 'wasm',
      enableMemPattern: provider === 'wasm',
    };

    const session = await ort.InferenceSession.create(onnxBytes, options);
    let detectedSize = GLR_SIZE;
    try {
      const meta = (
        session as unknown as {
          inputMetadata?: Array<{ shape?: ReadonlyArray<number | string> }>;
        }
      ).inputMetadata?.[0];
      const h = Number(meta?.shape?.[1]);
      if (Number.isFinite(h) && h >= 128 && h <= 512) {
        detectedSize = h;
      }
    } catch {
      detectedSize = GLR_SIZE;
    }

    let gpuDevice: GPUDevice | null = null;
    if (provider === 'webgpu') {
      const maybeDevice = (
        ort.env.webgpu as unknown as { device?: GPUDevice | Promise<GPUDevice> }
      ).device;
      gpuDevice = maybeDevice ? (await Promise.resolve(maybeDevice)) ?? null : null;
    }

    if (provider === 'webgpu' && enableGraphCapture && !gpuDevice) {
      await session.release();
      throw new Error('GPUDevice unavailable for graph capture');
    }

    return new OrtGlrSession(
      ort,
      session,
      provider,
      provider === 'webgpu' && enableGraphCapture,
      gpuDevice,
      detectedSize
    );
  }

  /**
   * Uploads 800 KB upright RGBA pixels directly into a static GPU buffer,
   * normalizes to NHWC float32 on-GPU (zero JS pixel loop, zero IOSurface leak),
   * and executes GLR inference. Returns `null` if WebGPU normalizer is unavailable.
   */
  async runRgbaGpu(rgba: Uint8ClampedArray): Promise<{ coords: Float32Array; vars: Float32Array } | null> {
    if (!this.rgbaNormalizer || !this.inputGpuBuf || !this.inputGpuTensor) return null;
    const ok = this.rgbaNormalizer.uploadAndNormalize(rgba, this.inputGpuBuf);
    if (!ok) return null;
    this.usedGpuNorm = true;
    const task = this.executeOnGpuInput();
    this.inFlight = task.catch(() => {});
    return task;
  }

  /**
   * Runs inference from a CPU ImageNet-normalized NHWC Float32Array `[1, 448, 448, 3]`.
   */
  async runNhwc(nhwc: Float32Array): Promise<{ coords: Float32Array; vars: Float32Array }> {
    const task = this.runNhwcImpl(nhwc);
    this.inFlight = task.catch(() => {});
    return task;
  }

  private async runNhwcImpl(nhwc: Float32Array): Promise<{ coords: Float32Array; vars: Float32Array }> {
    const expectedLen = 3 * this.inputSize * this.inputSize;
    const view = nhwc.length === expectedLen ? nhwc : nhwc.subarray(0, expectedLen);
    if (this.provider === 'webgpu' && this.gpuDevice && this.inputGpuBuf && this.inputGpuTensor) {
      this.gpuDevice.queue.writeBuffer(this.inputGpuBuf, 0, view.buffer, view.byteOffset, view.byteLength);
      return this.executeOnGpuInput();
    }

    const inputTensor = new this.ort.Tensor('float32', view, [1, this.inputSize, this.inputSize, 3]);
    let results: OrtTypes.InferenceSession.OnnxValueMapType | null = null;
    try {
      results = await this.session.run({ image_nhwc: inputTensor });
      const coordTensor = results.raw_coords;
      const varTensor = results.raw_log_vars;
      if (!coordTensor || !varTensor) {
        throw new Error(`Unexpected ORT outputs: ${Object.keys(results).join(', ')}`);
      }
      const rawCoords = (await coordTensor.getData(true)) as Float32Array;
      const rawVars = (await varTensor.getData(true)) as Float32Array;
      decodeGlrRawOutputs(rawCoords, rawVars, this.outCoords, this.outVars);
      return { coords: this.outCoords, vars: this.outVars };
    } finally {
      inputTensor.dispose();
      if (results) {
        for (const val of Object.values(results)) {
          val.dispose();
        }
      }
    }
  }

  private async executeOnGpuInput(): Promise<{ coords: Float32Array; vars: Float32Array }> {
    if (
      this.graphCaptureEnabled &&
      this.gpuDevice &&
      this.inputGpuTensor &&
      this.outCoordsGpuTensor &&
      this.outVarsGpuTensor &&
      this.outCoordsGpuBuf &&
      this.outVarsGpuBuf &&
      this.readCoordsBuf &&
      this.readVarsBuf
    ) {
      await this.session.run(
        { image_nhwc: this.inputGpuTensor },
        {
          raw_coords: this.outCoordsGpuTensor,
          raw_log_vars: this.outVarsGpuTensor,
        }
      );

      const enc = this.gpuDevice.createCommandEncoder();
      enc.copyBufferToBuffer(this.outCoordsGpuBuf, 0, this.readCoordsBuf, 0, COORDS_BYTES);
      enc.copyBufferToBuffer(this.outVarsGpuBuf, 0, this.readVarsBuf, 0, VARS_BYTES);
      this.gpuDevice.queue.submit([enc.finish()]);

      await Promise.all([
        this.readCoordsBuf.mapAsync(GPUMapMode.READ),
        this.readVarsBuf.mapAsync(GPUMapMode.READ),
      ]);
      try {
        const rawCoords = new Float32Array(this.readCoordsBuf.getMappedRange());
        const rawVars = new Float32Array(this.readVarsBuf.getMappedRange());
        decodeGlrRawOutputs(rawCoords, rawVars, this.outCoords, this.outVars);
      } finally {
        this.readCoordsBuf.unmap();
        this.readVarsBuf.unmap();
      }
      return { coords: this.outCoords, vars: this.outVars };
    }

    let results: OrtTypes.InferenceSession.OnnxValueMapType | null = null;
    try {
      results = await this.session.run({ image_nhwc: this.inputGpuTensor! });
      const coordTensor = results.raw_coords;
      const varTensor = results.raw_log_vars;
      if (!coordTensor || !varTensor) {
        throw new Error(`Unexpected ORT outputs: ${Object.keys(results).join(', ')}`);
      }
      const rawCoords = (await coordTensor.getData(true)) as Float32Array;
      const rawVars = (await varTensor.getData(true)) as Float32Array;
      decodeGlrRawOutputs(rawCoords, rawVars, this.outCoords, this.outVars);
      return { coords: this.outCoords, vars: this.outVars };
    } finally {
      if (results) {
        for (const val of Object.values(results)) {
          val.dispose();
        }
      }
    }
  }

  async dispose(): Promise<void> {
    await this.inFlight;
    this.rgbaNormalizer?.dispose();
    this.inputGpuBuf?.destroy();
    this.outCoordsGpuBuf?.destroy();
    this.outVarsGpuBuf?.destroy();
    this.readCoordsBuf?.destroy();
    this.readVarsBuf?.destroy();
    await this.session.release();
  }
}
