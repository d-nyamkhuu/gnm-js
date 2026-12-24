// Still uses the project's old name, so returning visitors keep their downloaded models.
const MODEL_CACHE_NAME = 'gnm-js-models-v11';
let cleanedOldCaches = false;

export interface FetchProgress {
  loaded: number;
  total: number;
  fromCache: boolean;
}

export interface GnmAssetUrls {
  /** Base directory containing `gnm_v4_landmarks.bin` and `gnm_v4_landmarks.json`. */
  dataDir: string;
  /** Pure WGSL compute graph JSON (`glr_wgsl_plan.json`). */
  glrWgslPlan: string;
  /** Pure WGSL FP16 weight binary (`glr_wgsl_fp16.bin`). */
  glrWgslWeights: string;
  /** Fallback ONNX Runtime FP16 model (`glr_head_small_fp16.onnx`). */
  glrOnnxFp16: string;
  /** Google GNM 383->68 OpenXR expression mapper TFLite. */
  expressionMapper: string;
  /** Self-hosted ORT WASM runtime directory (`wasm/ort/`). */
  ortWasmDir: string;
  /** Self-hosted MediaPipe WASM directory (`mediapipe/wasm`). */
  mediapipeWasmDir: string;
  /** Self-hosted MediaPipe Face Landmarker task (`mediapipe/face_landmarker.task`). */
  mediapipeModel: string;
}

/** Commit of `google/gnm-expression-mapper-v4` that this release was tested with. */
const EXPRESSION_MAPPER_REVISION = '90363294a9c1d3cefc2e983c6ab9e75ae34d178f';

export const HF_MODEL_URLS = {
  glrWgslPlan: './models/glr_wgsl_plan.json',
  glrWgslWeights: './models/glr_wgsl_fp16.bin',
  glrOnnxFp16: './models/glr_head_small_fp16.onnx',
  glrSmall:
    'https://huggingface.co/google/glr-v4/resolve/main/v4_0/tflite/glr_head_small/model.tflite',
  expressionMapper: `https://huggingface.co/google/gnm-expression-mapper-v4/resolve/${EXPRESSION_MAPPER_REVISION}/v4_0/tflite/gnm_head_pca_to_openxr/model.tflite`,
} as const;

export function resolveAssetUrl(baseUrl: string, relativePath: string): string {
  const normalizedBase = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
  const cleanRel = relativePath.replace(/^\.?\//, '');
  if (typeof window !== 'undefined' && window.location?.href) {
    return new URL(cleanRel, new URL(normalizedBase, window.location.href)).href;
  }
  return `${normalizedBase}${cleanRel}`;
}

export function resolveAssetUrls(
  assetsBaseUrl = './',
  overrides?: Partial<GnmAssetUrls>
): GnmAssetUrls {
  const base = assetsBaseUrl || './';
  return {
    dataDir: overrides?.dataDir ?? resolveAssetUrl(base, 'data').replace(/\/$/, ''),
    glrWgslPlan: overrides?.glrWgslPlan ?? resolveAssetUrl(base, 'models/glr_wgsl_plan.json'),
    glrWgslWeights: overrides?.glrWgslWeights ?? resolveAssetUrl(base, 'models/glr_wgsl_fp16.bin'),
    glrOnnxFp16: overrides?.glrOnnxFp16 ?? resolveAssetUrl(base, 'models/glr_head_small_fp16.onnx'),
    expressionMapper: overrides?.expressionMapper ?? HF_MODEL_URLS.expressionMapper,
    ortWasmDir: overrides?.ortWasmDir ?? resolveAssetUrl(base, 'wasm/ort/'),
    mediapipeWasmDir:
      overrides?.mediapipeWasmDir ?? resolveAssetUrl(base, 'mediapipe/wasm').replace(/\/$/, ''),
    mediapipeModel:
      overrides?.mediapipeModel ?? resolveAssetUrl(base, 'mediapipe/face_landmarker.task'),
  };
}

/** Static hosts often answer a missing file with `200` and an HTML page. */
function looksLikeHtml(bytes: Uint8Array): boolean {
  const head = new TextDecoder().decode(bytes.subarray(0, 256)).trimStart().toLowerCase();
  return head.startsWith('<!doctype html') || head.startsWith('<html');
}

function assertUsableAsset(bytes: Uint8Array, url: string): void {
  if (bytes.byteLength === 0) throw new Error(`Model file is empty: ${url}`);
  if (looksLikeHtml(bytes)) {
    throw new Error(`Expected a model file but received an HTML page (is it deployed?): ${url}`);
  }
}

function isSameOrigin(url: string): boolean {
  try {
    return new URL(url, location.href).origin === location.origin;
  } catch {
    return false;
  }
}

/** Removes one file from the persistent model cache, e.g. after it failed to parse. */
export async function evictCachedBinary(url: string): Promise<void> {
  if (typeof caches === 'undefined') return;
  try {
    await (await caches.open(MODEL_CACHE_NAME)).delete(url);
  } catch {
    // Cache API unavailable: nothing was stored.
  }
}

/**
 * Downloads a binary model file with Cache API persistence (when available)
 * and streaming progress reporting. Works with zero backend. Empty, truncated and
 * HTML responses are rejected and never cached.
 */
export async function fetchCachedBinary(
  url: string,
  onProgress?: (p: FetchProgress) => void
): Promise<Uint8Array> {
  const isDev = Boolean((import.meta as unknown as { env?: { DEV?: boolean } }).env?.DEV);
  const bypassLocalCache =
    isDev &&
    typeof location !== 'undefined' &&
    location.search.includes('remote=1') &&
    isSameOrigin(url);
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
        const bytes = new Uint8Array(await cached.arrayBuffer());
        if (bytes.byteLength > 0 && !looksLikeHtml(bytes)) {
          onProgress?.({ loaded: bytes.byteLength, total: bytes.byteLength, fromCache: true });
          return bytes;
        }
        await cache.delete(url);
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
    const bytes = new Uint8Array(buf);
    assertUsableAsset(bytes, url);
    onProgress?.({ loaded: buf.byteLength, total: buf.byteLength, fromCache: false });
    await storeInCache(url, buf, canCache);
    return bytes;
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

  assertUsableAsset(result, url);
  // With transfer compression, content-length counts the compressed bytes.
  if (contentLength > 0 && !response.headers.get('content-encoding') && loaded !== contentLength) {
    throw new Error(`Model download was truncated (${loaded} of ${contentLength} bytes): ${url}`);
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
