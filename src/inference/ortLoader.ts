import type * as OrtTypes from 'onnxruntime-web/webgpu';

export type OrtModule = typeof OrtTypes;

let cachedOrtPromise: Promise<OrtModule> | null = null;
let loadedVariant: 'jspi' | 'asyncify' = 'asyncify';

/**
 * Returns true when the browser supports native WebAssembly JSPI
 * (`WebAssembly.Suspending` + `WebAssembly.promising`, shipped in Safari 27+,
 * Chrome 137+, and Firefox 153+).
 *
 * On Safari/WebKit, loading `onnxruntime-web/jspi` (`17.9 MB`, zero Asyncify
 * instrumentation) avoids WebKit bug 304810 / microsoft/onnxruntime#26827 where
 * OMG JIT compilation of 1.5 MB Asyncify WASM function bodies causes a 5+ GB
 * memory runaway and Jetsam tab crash after ~200–400 inferences.
 */
export function hasWasmJspi(): boolean {
  if (typeof WebAssembly === 'undefined') return false;
  const wa = WebAssembly as unknown as Record<string, unknown>;
  return typeof wa.Suspending === 'function' && typeof wa.promising === 'function';
}

export function getLoadedOrtVariant(): 'jspi' | 'asyncify' {
  return loadedVariant;
}

export async function loadOrtModule(): Promise<OrtModule> {
  if (cachedOrtPromise) return cachedOrtPromise;

  cachedOrtPromise = (async () => {
    if (hasWasmJspi()) {
      try {
        const mod = (await import('onnxruntime-web/jspi')) as unknown as OrtModule;
        loadedVariant = 'jspi';
        return mod;
      } catch (err) {
        console.warn('[ORT] JSPI import failed, falling back to Asyncify WebGPU build:', err);
      }
    }
    const mod = await import('onnxruntime-web/webgpu');
    loadedVariant = 'asyncify';
    return mod;
  })();

  return cachedOrtPromise;
}
