import * as ort from 'onnxruntime-web/webgpu';
import { GpuVideoCropper } from './gpuVideoCrop';
import { CropRoi } from './roi';

export type ActiveAccelerator = 'webgpu' | 'wasm';

export interface OrtGlrCapabilities {
  crossOriginIsolated: boolean;
  threadCount: number;
  webgpu: boolean;
  shaderF16: boolean;
  isMobile: boolean;
}

const GLR_SIZE = 448;
const GLR_INPUT_LEN = 3 * GLR_SIZE * GLR_SIZE; // 602,112
const GLR_LANDMARKS = 729;
const COORDS_BYTES = GLR_LANDMARKS * 2 * 4; // 5,832 bytes
const VARS_BYTES = GLR_LANDMARKS * 1 * 4; // 2,916 bytes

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
 *   extra ~29 MB WASM pthread workers (~250-350 MB RAM saved on iOS Safari).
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

/**
 * Decodes GLR v4 raw warped coordinates (`t_880`) and raw log-variances (`t_879`)
 * into ROI pixel coordinates `[0..447]` and pixel^2 variances.
 * Moving these 12 lightweight elementwise ops out of ONNX into 0.01ms TS removes
 * `Sign`, `LessOrEqual`, `Where`, `Abs`, `Min`, `Exp` so 100% of the ONNX graph
 * runs natively on WebGPU with Graph Capture enabled.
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
    outCoords[i] = (unwarp + 1.0) * 223.5; // (unwarp + 1) * 0.5 * 447.0
  }
  for (let i = 0; i < GLR_LANDMARKS; i++) {
    outVars[i] = Math.exp(rawLogVars[i]) * 50176.0;
  }
}

export class OrtGlrSession {
  private readonly session: ort.InferenceSession;
  readonly provider: ActiveAccelerator;
  readonly graphCaptureEnabled: boolean;
  private readonly gpuDevice: GPUDevice | null;
  private readonly videoCropper: GpuVideoCropper | null;

  // Static pre-allocated GPU buffers (reused across every frame -> zero GC / zero VRAM growth)
  private readonly inputGpuBuf: GPUBuffer | null;
  private readonly outCoordsGpuBuf: GPUBuffer | null;
  private readonly outVarsGpuBuf: GPUBuffer | null;
  private readonly readCoordsBuf: GPUBuffer | null;
  private readonly readVarsBuf: GPUBuffer | null;
  private readonly inputGpuTensor: ort.Tensor | null;
  private readonly outCoordsGpuTensor: ort.Tensor | null;
  private readonly outVarsGpuTensor: ort.Tensor | null;

  private readonly outCoords = new Float32Array(GLR_LANDMARKS * 2);
  private readonly outVars = new Float32Array(GLR_LANDMARKS);
  private usedZeroCopyCrop = false;

  private constructor(
    session: ort.InferenceSession,
    provider: ActiveAccelerator,
    graphCaptureEnabled: boolean,
    gpuDevice: GPUDevice | null
  ) {
    this.session = session;
    this.provider = provider;
    this.graphCaptureEnabled = graphCaptureEnabled;
    this.gpuDevice = gpuDevice;

    if (provider === 'webgpu' && gpuDevice) {
      let cropper: GpuVideoCropper | null = null;
      try {
        cropper = new GpuVideoCropper(gpuDevice);
      } catch (err) {
        console.warn('[GLR] GpuVideoCropper init failed, falling back to CPU crop:', err);
      }
      this.videoCropper = cropper;

      // Static input GPUBuffer for zero-copy video crop AND graph capture
      this.inputGpuBuf = gpuDevice.createBuffer({
        size: GLR_INPUT_LEN * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      this.inputGpuTensor = ort.Tensor.fromGpuBuffer(this.inputGpuBuf, {
        dataType: 'float32',
        dims: [1, 3, GLR_SIZE, GLR_SIZE],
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
      this.videoCropper = null;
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

  private zeroCopyDisabled = false;

  get zeroCopyVideoActive(): boolean {
    return this.usedZeroCopyCrop && !this.zeroCopyDisabled;
  }

  disableZeroCopyVideo(): void {
    this.zeroCopyDisabled = true;
    this.usedZeroCopyCrop = false;
  }

  static async create(
    onnxBytes: Uint8Array,
    provider: ActiveAccelerator,
    enableGraphCapture = false
  ): Promise<OrtGlrSession> {
    await initOrtRuntime(provider === 'webgpu');

    const ep: ort.InferenceSession.ExecutionProviderConfig =
      provider === 'webgpu'
        ? ({
            name: 'webgpu',
            preferredLayout: 'NCHW',
            storageBufferCacheMode: 'bucket',
            uniformBufferCacheMode: 'simple',
            defaultBufferCacheMode: 'bucket',
          } as ort.InferenceSession.ExecutionProviderConfig)
        : 'wasm';

    const options: ort.InferenceSession.SessionOptions = {
      executionProviders: [ep],
      graphOptimizationLevel: 'all',
      enableGraphCapture: provider === 'webgpu' && enableGraphCapture,
      preferredOutputLocation: provider === 'webgpu' && enableGraphCapture ? 'gpu-buffer' : 'cpu',
      enableCpuMemArena: provider === 'wasm',
      enableMemPattern: provider === 'wasm',
    };

    const session = await ort.InferenceSession.create(onnxBytes, options);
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

    return new OrtGlrSession(session, provider, provider === 'webgpu' && enableGraphCapture, gpuDevice);
  }

  /**
   * Attempts zero-copy GPU crop from an HTMLVideoElement directly into `inputGpuBuf`,
   * then runs inference. Returns `null` if zero-copy GPU crop is unavailable so
   * caller can fall back cleanly to `runNchw()`.
   */
  async runVideoZeroCopy(
    video: HTMLVideoElement,
    srcWidth: number,
    srcHeight: number,
    roi: CropRoi
  ): Promise<{ coords: Float32Array; vars: Float32Array } | null> {
    if (this.zeroCopyDisabled || !this.videoCropper || !this.inputGpuBuf || !this.inputGpuTensor) {
      return null;
    }
    const ok = this.videoCropper.cropVideoToBuffer(video, srcWidth, srcHeight, roi, this.inputGpuBuf);
    if (!ok) return null;
    this.usedZeroCopyCrop = true;
    return this.executeOnGpuInput();
  }

  /**
   * Runs inference from a CPU ImageNet-normalized NCHW Float32Array `[1, 3, 448, 448]`.
   */
  async runNchw(nchw: Float32Array): Promise<{ coords: Float32Array; vars: Float32Array }> {
    if (this.provider === 'webgpu' && this.gpuDevice && this.inputGpuBuf && this.inputGpuTensor) {
      this.gpuDevice.queue.writeBuffer(this.inputGpuBuf, 0, nchw.buffer, nchw.byteOffset, nchw.byteLength);
      return this.executeOnGpuInput();
    }

    const inputTensor = new ort.Tensor('float32', nchw, [1, 3, GLR_SIZE, GLR_SIZE]);
    let results: ort.InferenceSession.OnnxValueMapType | null = null;
    try {
      results = await this.session.run({ image_nchw: inputTensor });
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
        { image_nchw: this.inputGpuTensor },
        {
          raw_coords: this.outCoordsGpuTensor,
          raw_log_vars: this.outVarsGpuTensor,
        }
      );

      // Copy only 8.7 KB of output floats into reusable MAP_READ staging buffers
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

    // Standard WebGPU (without Graph Capture, still using static GPU input buffer!)
    let results: ort.InferenceSession.OnnxValueMapType | null = null;
    try {
      results = await this.session.run({ image_nchw: this.inputGpuTensor! });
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

  dispose(): void {
    this.videoCropper?.dispose();
    this.inputGpuBuf?.destroy();
    this.outCoordsGpuBuf?.destroy();
    this.outVarsGpuBuf?.destroy();
    this.readCoordsBuf?.destroy();
    this.readVarsBuf?.destroy();
    void this.session.release();
  }
}
