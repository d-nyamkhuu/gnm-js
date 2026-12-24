import { defineConfig, type Plugin } from 'vite';
import fs from 'node:fs';
import path from 'node:path';
import { remoteDevPlugin } from './scripts/remoteDevPlugin';

/**
 * Copies required `onnxruntime-web` WASM/MJS binaries into `public/wasm/ort/`
 * so ONNX Runtime Web loads same-origin with zero external CDN dependency:
 * `jspi`/`asyncify` for WebGPU and the plain build for multi-threaded CPU inference.
 */
function copyRuntimeWasmPlugin(): Plugin {
  const ortSrc = path.resolve(__dirname, 'node_modules/onnxruntime-web/dist');
  const ortDest = path.resolve(__dirname, 'public/wasm/ort');
  const ortFiles = [
    'ort-wasm-simd-threaded.jspi.mjs',
    'ort-wasm-simd-threaded.jspi.wasm',
    'ort-wasm-simd-threaded.asyncify.mjs',
    'ort-wasm-simd-threaded.asyncify.wasm',
    'ort-wasm-simd-threaded.mjs',
    'ort-wasm-simd-threaded.wasm',
  ];

  const syncAll = () => {
    if (!fs.existsSync(ortSrc)) return;
    fs.mkdirSync(ortDest, { recursive: true });
    // Remove runtimes that earlier versions copied, so they are not deployed.
    for (const file of fs.readdirSync(ortDest)) {
      if (file.startsWith('ort-wasm-') && !ortFiles.includes(file)) fs.rmSync(path.join(ortDest, file));
    }
    for (const file of ortFiles) {
      const from = path.join(ortSrc, file);
      const to = path.join(ortDest, file);
      if (!fs.existsSync(from) || !fs.statSync(from).isFile()) continue;
      if (!fs.existsSync(to) || fs.statSync(from).size !== fs.statSync(to).size) {
        fs.copyFileSync(from, to);
      }
    }
  };

  return {
    name: 'copy-runtime-wasm',
    buildStart() {
      syncAll();
    },
    // Populate public/ before Vite indexes static files on a clean checkout.
    configResolved() {
      syncAll();
    },
    // Vite also emits the binaries that the ORT bundles reference by URL. `wasmPaths` always
    // points at `wasm/ort/`, so those copies are never requested.
    generateBundle(_options, bundle) {
      for (const name of Object.keys(bundle)) {
        if (/ort-wasm-simd-threaded[^/]*\.wasm$/.test(name)) delete bundle[name];
      }
    },
  };
}

const isRemoteDev = process.env.GNM_REMOTE_DEV === '1';

export default defineConfig({
  base: './',
  plugins: [copyRuntimeWasmPlugin(), remoteDevPlugin()],
  optimizeDeps: {
    exclude: ['onnxruntime-web', 'onnxruntime-web/jspi', 'onnxruntime-web/webgpu'],
  },
  server: {
    host: true,
    port: 5173,
    allowedHosts: isRemoteDev ? true : undefined,
    hmr: isRemoteDev ? false : undefined,
    headers: {
      'Cross-Origin-Embedder-Policy': 'require-corp',
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Resource-Policy': 'same-origin',
    },
  },
  preview: {
    headers: {
      'Cross-Origin-Embedder-Policy': 'require-corp',
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Resource-Policy': 'same-origin',
    },
  },
  build: {
    target: 'es2022',
    sourcemap: false,
  },
});
