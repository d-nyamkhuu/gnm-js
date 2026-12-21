/* Lightweight COOP/COEP Service Worker for GitHub Pages so SharedArrayBuffer
 * and multi-threaded LiteRT.js XNNPACK WASM (`threads: true`) work with zero backend.
 */
self.addEventListener('install', () => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') {
    return;
  }

  // Only intercept same-origin navigation/asset responses to add COOP/COEP headers.
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) {
    return;
  }

  event.respondWith(
    fetch(req)
      .then((response) => {
        if (response.status === 0 || response.type === 'opaque' || response.type === 'opaqueredirect') {
          return response;
        }
        const headers = new Headers(response.headers);
        headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
        headers.set('Cross-Origin-Opener-Policy', 'same-origin');
        headers.set('Cross-Origin-Resource-Policy', 'same-origin');
        return new Response(response.body, {
          status: response.status,
          statusText: response.statusText,
          headers,
        });
      })
      .catch((err) => {
        console.error('[coi-sw] fetch failed:', err);
        throw err;
      })
  );
});
