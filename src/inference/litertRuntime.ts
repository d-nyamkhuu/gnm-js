import {
  CompiledModel,
  isWebGPUSupported,
  loadAndCompile,
  loadLiteRt,
  supportsFeature,
} from '@litertjs/core';

export type ActiveAccelerator = 'webgpu' | 'wasm';

export interface CompiledResult {
  model: CompiledModel;
  accelerator: ActiveAccelerator;
  fullyAccelerated: boolean;
}

let initPromise: Promise<{ jspi: boolean; webgpu: boolean }> | null = null;

/**
 * Loads the LiteRT.js WASM runtime once from `./wasm/litert/`.
 */
export function initLiteRtRuntime(): Promise<{ jspi: boolean; webgpu: boolean }> {
  if (!initPromise) {
    initPromise = (async () => {
      let jspi = false;
      try {
        jspi = await supportsFeature('jspi');
      } catch {
        jspi = false;
      }

      const webgpu = await probeWebGpuUsable();

      try {
        await loadLiteRt('./wasm/litert/', { jspi });
      } catch (err) {
        // Fallback without JSPI if the JSPI binary fails to instantiate.
        if (jspi) {
          console.warn('[LiteRT] JSPI load failed, falling back to standard WASM:', err);
          jspi = false;
          await loadLiteRt('./wasm/litert/', { jspi: false });
        } else {
          throw err;
        }
      }

      return { jspi, webgpu };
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
 * automatic fallback to XNNPACK WASM CPU execution.
 */
export async function compileTfliteModel(
  modelBytes: Uint8Array,
  options: { preferWebGpu: boolean; fp16Gpu?: boolean }
): Promise<CompiledResult> {
  const { webgpu } = await initLiteRtRuntime();

  if (options.preferWebGpu && webgpu) {
    try {
      const compiled = await loadAndCompile(modelBytes, {
        accelerator: 'webgpu',
        gpuOptions: { precision: options.fp16Gpu === false ? 'fp32' : 'fp16' },
      });
      return {
        model: compiled,
        accelerator: 'webgpu',
        fullyAccelerated: compiled.isFullyAccelerated,
      };
    } catch (err) {
      console.warn('[LiteRT] WebGPU compilation failed, falling back to WASM:', err);
    }
  }

  const compiled = await loadAndCompile(modelBytes, { accelerator: 'wasm' });
  return {
    model: compiled,
    accelerator: 'wasm',
    fullyAccelerated: compiled.isFullyAccelerated,
  };
}
