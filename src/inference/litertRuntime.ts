import {
  CompiledModel,
  getGlobalLiteRt,
  isWebGPUSupported,
  loadAndCompile,
  loadLiteRt,
  supportsFeature,
} from '@litertjs/core';

export type ActiveAccelerator = 'webgpu' | 'wasm';

export interface LiteRtCapabilities {
  jspi: boolean;
  relaxedSimd: boolean;
  crossOriginIsolated: boolean;
  threads: boolean;
  threadCount: number;
  webgpu: boolean;
}

export interface CompiledResult {
  model: CompiledModel;
  accelerator: ActiveAccelerator;
  fullyAccelerated: boolean;
}

let initPromise: Promise<LiteRtCapabilities> | null = null;

/**
 * Loads the LiteRT.js WASM runtime once from `./wasm/litert/`.
 *
 * Prefers multi-threaded XNNPACK WASM (`threads: true`, requires COOP/COEP
 * `crossOriginIsolated` + `relaxedSimd`) so CPU inference runs across multiple
 * mobile cores (~3x faster than single-threaded WASM), while keeping full
 * WebGPU acceleration available.
 */
export function initLiteRtRuntime(): Promise<LiteRtCapabilities> {
  if (!initPromise) {
    initPromise = (async () => {
      let relaxedSimd = false;
      let canThreads = false;
      let canJspi = false;

      try {
        relaxedSimd = await supportsFeature('relaxedSimd');
      } catch {
        relaxedSimd = false;
      }
      try {
        canThreads = relaxedSimd && (await supportsFeature('threads'));
      } catch {
        canThreads = false;
      }
      try {
        canJspi = await supportsFeature('jspi');
      } catch {
        canJspi = false;
      }

      const webgpu = await probeWebGpuUsable();
      let activeThreads = false;
      let activeJspi = false;

      if (canThreads) {
        try {
          await loadLiteRt('./wasm/litert/', { threads: true });
          activeThreads = true;
        } catch (err) {
          console.warn('[LiteRT] Threaded WASM load failed, falling back:', err);
        }
      }

      if (!activeThreads && canJspi) {
        try {
          await loadLiteRt('./wasm/litert/', { jspi: true });
          activeJspi = true;
        } catch (err) {
          console.warn('[LiteRT] JSPI WASM load failed, falling back to standard WASM:', err);
        }
      }

      if (!activeThreads && !activeJspi) {
        await loadLiteRt('./wasm/litert/', {});
      }

      let threadCount = 1;
      try {
        threadCount = getGlobalLiteRt().liteRtWasm.getThreadCount() || 1;
      } catch {
        threadCount = activeThreads ? Math.min(4, navigator.hardwareConcurrency || 4) : 1;
      }

      return {
        jspi: activeJspi,
        relaxedSimd,
        crossOriginIsolated: Boolean(globalThis.crossOriginIsolated),
        threads: activeThreads,
        threadCount,
        webgpu,
      };
    })();
  }
  return initPromise;
}

async function probeWebGpuUsable(): Promise<boolean> {
  if (!isWebGPUSupported()) return false;
  try {
    const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
    if (!gpu) return false;
    const adapter = await gpu.requestAdapter();
    return adapter !== null;
  } catch {
    return false;
  }
}

/**
 * Compiles a `.tflite` buffer on WebGPU (when preferred and available) with
 * optional automatic fallback to XNNPACK WASM CPU execution.
 */
export async function compileTfliteModel(
  modelBytes: Uint8Array,
  options: { preferWebGpu: boolean; fp16Gpu?: boolean; allowWasmFallback?: boolean }
): Promise<CompiledResult> {
  const { webgpu, threads, threadCount } = await initLiteRtRuntime();
  const allowFallback = options.allowWasmFallback ?? true;

  if (options.preferWebGpu && webgpu) {
    try {
      const compiled = await loadAndCompile(modelBytes, {
        accelerator: 'webgpu',
        gpuOptions: { precision: options.fp16Gpu ? 'fp16' : 'fp32' },
      });
      return {
        model: compiled,
        accelerator: 'webgpu',
        fullyAccelerated: compiled.isFullyAccelerated,
      };
    } catch (err) {
      if (!allowFallback) {
        throw err;
      }
      console.warn('[LiteRT] WebGPU compilation failed, falling back to WASM:', err);
    }
  } else if (options.preferWebGpu && !allowFallback) {
    throw new Error('WebGPU adapter unavailable');
  }

  const cpuThreads = threads ? Math.min(4, Math.max(2, threadCount)) : 1;
  const compiled = await loadAndCompile(modelBytes, {
    accelerator: 'wasm',
    cpuOptions: { numThreads: cpuThreads },
  });
  return {
    model: compiled,
    accelerator: 'wasm',
    fullyAccelerated: compiled.isFullyAccelerated,
  };
}
