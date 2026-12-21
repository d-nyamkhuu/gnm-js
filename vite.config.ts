import { defineConfig, type Plugin } from 'vite';
import fs from 'node:fs';
import path from 'node:path';

/**
 * Copies `@litertjs/core/wasm/*` into `public/wasm/litert/` (or serves them in dev)
 * so LiteRT.js loads its WebAssembly / XNNPACK / WebGPU binaries from same-origin
 * with zero external CDN dependency and works cleanly in mobile browsers.
 */
function copyLiteRtWasmPlugin(): Plugin {
  const srcDir = path.resolve(__dirname, 'node_modules/@litertjs/core/wasm');
  const destDir = path.resolve(__dirname, 'public/wasm/litert');

  const syncWasm = () => {
    if (!fs.existsSync(srcDir)) return;
    fs.mkdirSync(destDir, { recursive: true });
    for (const file of fs.readdirSync(srcDir)) {
      const from = path.join(srcDir, file);
      const to = path.join(destDir, file);
      if (!fs.statSync(from).isFile()) continue;
      if (!fs.existsSync(to) || fs.statSync(from).size !== fs.statSync(to).size) {
        fs.copyFileSync(from, to);
      }
    }
  };

  return {
    name: 'copy-litert-wasm',
    buildStart() {
      syncWasm();
    },
    configureServer() {
      syncWasm();
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [copyLiteRtWasmPlugin()],
  optimizeDeps: {
    exclude: ['@litertjs/core'],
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
