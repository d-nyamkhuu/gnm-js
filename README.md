# GNM-JS — Real-Time OpenXR Avatar Studio

100% client-side, zero-backend web implementation of [Google GNM Head Prediction](https://google.github.io/GNM/prediction/) driving rigged Khronos OpenXR (`XR_ANDROID_face_tracking`) 3D avatars in real time on mobile and desktop browsers.

## Architecture (Zero Backend)

```
Phone Camera / Video / Image
   │
   ▼  Adaptive 448×448 ROI crop (LandmarkTracker port, expansion = 0.2)
GLR v4 Edge XXS (16.7 MB FP16 .onnx) ──► ONNX Runtime Web (WebGPU FP16 → Multi-threaded SIMD WASM)
   │  729 dense landmarks (663 face + 66 tongue, incl. 16 iris) + per-point sigma
   ▼
Real-Time 3D GNM Fitter (TypeScript, 876 KB GNM-729 basis)
   │  • 6-DoF rigid head pose (front-facing anchors)
   │  • Online 48-dim identity calibration
   │  • 4-region block-diagonal PCA expression solver (152 dims, 99.74% variance)
   │  • Bilateral 2-DoF iris eye-gaze solver + 6-frame neutral stabilization
   ▼
GNM OpenXR Expression Mapper v4 (2.6 MB .tflite) ──► Zero-WASM Pure-TypeScript MLP (~0.5 ms)
   │  383 PCA coeffs → 68 OpenXR blendshapes (63 face + 5 tongue)
   ▼
Google OpenXR Postprocessors (TypeScript port)
   │  EyeLookConverter + TonguePostprocessor + SelectiveSmoothing + EyeWinkCalibration
   ▼
Three.js OpenXR Avatar Viewport
      4 official rigged .glb avatars + custom .glb upload + 68-channel manual rig controls
```

## Quick Start

```bash
npm install
npm run dev
```

Build a static production bundle (deployable to GitHub Pages, Vercel, Netlify, or Cloudflare Pages with zero backend):

```bash
npm run build
npm run preview
```

### Opening on a Mobile Phone Camera

Mobile browsers require **HTTPS** for `navigator.mediaDevices.getUserMedia`:

- **Static deploy (recommended)**: Deploy `dist/` to GitHub Pages, Vercel, or Cloudflare Pages (automatic HTTPS), then open the URL on your phone.
- **Local LAN testing**: Run `npm run dev` and expose port `5173` over an HTTPS tunnel (e.g., `cloudflared tunnel --url http://localhost:5173` or `ngrok http 5173`).

On first load, the browser caches `public/models/glr_head_small_fp16.onnx` (~16.7 MB, converted from Google's Apache-2.0 `glr_head_small/model.tflite` with fused `LayerNormalization`, native `Gelu`, and an FP32 decode head) and `gnm_head_pca_to_openxr/model.tflite` (~2.6 MB from Hugging Face) via the browser Cache API. A lightweight COOP/COEP service worker (`public/coi-serviceworker.js`) unlocks `SharedArrayBuffer` on GitHub Pages for multi-threaded SIMD128 WASM fallback when WebGPU is unavailable.

## Regenerating Derived Assets

`public/data/gnm_v4_landmarks.bin` (~876 KiB) slices `gnm_head.npz` (54 MB) to just the 729 GLR landmark vertices (Python stdlib only):

```bash
python3 scripts/extract_gnm_729.py \
  --gnm-npz /path/to/gnm_head.npz \
  --glr-metadata /path/to/glr_head_small/metadata.json \
  --mapper-metadata /path/to/gnm_head_pca_to_openxr/metadata.json \
  --out-dir public/data
```

To regenerate `public/models/glr_head_small_fp16.onnx` from Google's `glr_head_small/model.tflite` and verify accuracy against `ai-edge-litert`:

```bash
python3 scripts/convert_glr_to_onnx.py \
  --tflite /path/to/glr_head_small/model.tflite \
  --out-fp32 /tmp/glr_head_small_fp32.onnx \
  --out-fp16 public/models/glr_head_small_fp16.onnx \
  --verify-images public/samples/image_01.jpg public/samples/image_03.jpg
```

## Attribution & License

- GNM v4.0 models (`google/glr-v4`, `google/gnm-expression-mapper-v4`), sample media, and OpenXR `.glb` avatars (`avatar1.glb`–`avatar4.glb`) are derived from [google/GNM](https://github.com/google/GNM) and [android/xr-unity-samples](https://github.com/android/xr-unity-samples), licensed under Apache 2.0.
- This repository is licensed under the license in [LICENSE](./LICENSE).