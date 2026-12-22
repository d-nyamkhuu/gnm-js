const MODEL_CACHE_NAME = 'gnm-js-models-v10';
let cleanedOldCaches = false;

export interface FetchProgress {
  loaded: number;
  total: number;
  fromCache: boolean;
}

export const HF_MODEL_URLS = {
  glrWgslPlan: './models/glr_wgsl_plan.json',
  glrWgslWeights: './models/glr_wgsl_fp16.bin',
  glrOnnxFp16: './models/glr_head_small_fp16.onnx',
  glrSmall:
    'https://huggingface.co/google/glr-v4/resolve/main/v4_0/tflite/glr_head_small/model.tflite',
  expressionMapper:
    'https://huggingface.co/google/gnm-expression-mapper-v4/resolve/main/v4_0/tflite/gnm_head_pca_to_openxr/model.tflite',
} as const;

/**
 * Downloads a binary model file with Cache API persistence (when available)
 * and streaming progress reporting. Works with zero backend.
 */
export async function fetchCachedBinary(
  url: string,
  onProgress?: (p: FetchProgress) => void
): Promise<Uint8Array> {
  const bypassLocalCache =
    import.meta.env.DEV &&
    typeof location !== 'undefined' &&
    location.search.includes('remote=1') &&
    url.startsWith('./models/');
  const canCache = !bypassLocalCache && typeof caches !== 'undefined';

  if (canCache) {
    try {
      if (!cleanedOldCaches) {
        cleanedOldCaches = true;
        const keys = await caches.keys();
        for (const k of keys) {
          if (k.startsWith('gnm-js-models-') && k !== MODEL_CACHE_NAME) {
            void caches.delete(k);
          }
        }
      }
      const cache = await caches.open(MODEL_CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        const buf = await cached.arrayBuffer();
        onProgress?.({ loaded: buf.byteLength, total: buf.byteLength, fromCache: true });
        return new Uint8Array(buf);
      }
    } catch {
      // Cache API may fail in private browsing or insecure LAN contexts; fall through to network.
    }
  }

  const fetchUrl = bypassLocalCache ? `${url}${url.includes('?') ? '&' : '?'}cb=${Date.now()}` : url;
  const response = await fetch(fetchUrl, {
    mode: 'cors',
    credentials: 'omit',
    cache: bypassLocalCache ? 'no-store' : 'default',
  });
  if (!response.ok) {
    throw new Error(`Failed to fetch model (${response.status} ${response.statusText}): ${url}`);
  }

  const contentLength = Number(response.headers.get('content-length') ?? 0);
  if (!response.body) {
    const buf = await response.arrayBuffer();
    onProgress?.({ loaded: buf.byteLength, total: buf.byteLength, fromCache: false });
    await storeInCache(url, buf, canCache);
    return new Uint8Array(buf);
  }

  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      loaded += value.byteLength;
      onProgress?.({
        loaded,
        total: contentLength > 0 ? contentLength : loaded,
        fromCache: false,
      });
    }
  }

  const result = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    result.set(chunk, offset);
    offset += chunk.byteLength;
  }

  await storeInCache(url, result.buffer, canCache);
  return result;
}

async function storeInCache(
  url: string,
  buffer: ArrayBuffer,
  canCache: boolean
): Promise<void> {
  if (!canCache) return;
  try {
    const cache = await caches.open(MODEL_CACHE_NAME);
    const resp = new Response(buffer.slice(0), {
      headers: {
        'Content-Type': 'application/octet-stream',
        'Content-Length': String(buffer.byteLength),
      },
    });
    await cache.put(url, resp);
  } catch {
    // Ignore storage quota or private mode errors.
  }
}
