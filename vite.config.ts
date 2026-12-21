import { defineConfig, type Plugin } from 'vite';
import fs from 'node:fs';
import path from 'node:path';

/**
 * Copies `@litertjs/core/wasm/*` into `public/wasm/litert/` (or serves them in dev)
 * so LiteRT.js loads its WebAssembly / XNNPACK / WebGPU binaries from same-origin
 * with zero external CDN dependency and works cleanly in mobile browsers.
 */
function copyRuntimeWasmPlugin(): Plugin {
  const litertSrc = path.resolve(__dirname, 'node_modules/@litertjs/core/wasm');
  const litertDest = path.resolve(__dirname, 'public/wasm/litert');
  const ortSrc = path.resolve(__dirname, 'node_modules/onnxruntime-web/dist');
  const ortDest = path.resolve(__dirname, 'public/wasm/ort');
  const ortFiles = [
    'ort-wasm-simd-threaded.jsep.mjs',
    'ort-wasm-simd-threaded.jsep.wasm',
    'ort-wasm-simd-threaded.asyncify.mjs',
    'ort-wasm-simd-threaded.asyncify.wasm',
    'ort-wasm-simd-threaded.mjs',
    'ort-wasm-simd-threaded.wasm',
  ];

  const syncDir = (srcDir: string, destDir: string, allowList?: string[]) => {
    if (!fs.existsSync(srcDir)) return;
    fs.mkdirSync(destDir, { recursive: true });
    const entries = allowList ?? fs.readdirSync(srcDir);
    for (const file of entries) {
      const from = path.join(srcDir, file);
      const to = path.join(destDir, file);
      if (!fs.existsSync(from) || !fs.statSync(from).isFile()) continue;
      if (!fs.existsSync(to) || fs.statSync(from).size !== fs.statSync(to).size) {
        fs.copyFileSync(from, to);
      }
    }
  };

  const syncAll = () => {
    syncDir(litertSrc, litertDest);
    syncDir(ortSrc, ortDest, ortFiles);
  };

  return {
    name: 'copy-runtime-wasm',
    buildStart() {
      syncAll();
    },
    configureServer() {
      syncAll();
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [copyRuntimeWasmPlugin()],
  optimizeDeps: {
    exclude: ['@litertjs/core', 'onnxruntime-web'],
  },
  server: {
    host: true,
    port: 5173,
  },
  build: {
    target: 'es2022',
    sourcemap: false,
  },
});
