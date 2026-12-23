# GNM-JS — Real-Time OpenXR Avatar Studio

**100% client-side, zero-backend** web implementation of [Google GNM Head Prediction](https://google.github.io/GNM/prediction/) driving rigged Khronos OpenXR (`XR_ANDROID_face_tracking`) 3D avatars in real time on mobile phones and desktop browsers.

- **Live Demo (GitHub Pages):** https://d-nyamkhuu.github.io/gnm-js/
- **Direct Turbo 60 FPS Mode:** https://d-nyamkhuu.github.io/gnm-js/?mode=turbo

![GNM-JS Live Tracking with Bloop](docs/images/progress_final_turbo60_bloop.png)

---

## Meet the OpenXR Cast

GNM-JS ships with **4 original procedural stylized 3D OpenXR characters** (`scripts/generate_stylized_avatars.py`, ~2.4 MB each with glTF 2.0 sparse morph compression), plus drag-and-drop upload for any custom Khronos OpenXR `.glb` avatar:

![Stylized OpenXR Cast: Bloop, Ribbit, Mochi, and Zorp](docs/images/stylized_cast_showcase.png)

| Character | File | Full 68-OpenXR + 5-Bone Rig Highlights |
| --- | --- | --- |
| **Bloop** | `public/avatars/avatar1.glb` | Mint-teal monster buddy · curved ivory horns, goofy buck teeth, bushy brows, purple hoodie |
| **Ribbit** | `public/avatars/avatar2.glb` | Chubby frog prince · bulging golden frog eyes, tilted metallic crown, extra-long stretchy frog tongue |
| **Mochi** | `public/avatars/avatar3.glb` | Ginger dumpling cat · tufted ears, whiskers, tiny kitty fangs, emerald eyes, red collar & gold bell |
| **Zorp** | `public/avatars/avatar4.glb` | Lavender space alien · glowing cyan antennae, pointed ears, electric-blue eyes, retro spacesuit |

Every character implements all **68 `XR_ANDROID_face_tracking` blendshapes** (`BrowLowererL` … `TongueDown`), an enclosed dark 3D oral cavity, articulated 3D eyelids, glossy 512×512 gradient iris textures, and the 5-joint hierarchical skeleton (`cn_neckBase_jnt` → `cn_neckMid_jnt` → `cn_head_jnt` → `lf_eye_jnt` / `rt_eye_jnt`).

The studio and library use the same `OpenXRAvatarDriver`. On these four rigs the eight gaze targets move the eyelids while the eye joints turn the pupils. When the eye vectors are zero, the driver derives rotation from the gaze weights. Blinks take precedence over squints, and lip contact reduces mouth opening during speech. These adjustments leave the tracker output unchanged.

Run `npm run test:avatars` to check the exported GLBs against the GNM channel order and exercise each expression in both mirror modes.

---

## Dual-Mode Tracking Architecture (Zero Backend)

You can switch with **one tap** in the bottom control dock between two complementary 100% on-device engines:

```
                      Phone Camera / Demo Video / Photo
                                      │
          ┌───────────────────────────┴───────────────────────────┐
          ▼  MODE A: GNM HQ (68 OpenXR + Tongue)                  ▼  MODE B: Turbo 60 (Sustained 30–60 FPS)
  Adaptive 448×448 ROI crop (GPU canvas)                  Self-hosted MediaPipe Face Landmarker
          │  copyExternalImageToTexture (0 CPU readback)          │  256×256 CNN (~0.15 GFLOPs, 3.6 MB)
          ▼                                                       │  WASM SIMD XNNPACK (~8.1 ms on iPhone 16 Pro)
  Pure WGSL FP16 Engine (glr_head_small, 9.24 GFLOPs)             ▼
  • 130 custom WGSL dispatches in ONE GPU compute pass    478 Landmarks + 52 ARKit Blendshapes + 4×4 3D Pose
  • Zero WASM / Zero ONNX Runtime on WebGPU f16 devices           │  Exact 52→68 OpenXR mapping + binocular gaze
  • Flash-Conv fused stem (op[1]+op[2], -19.3 MB VRAM)            │  One-Euro deadband filter (0.0025 rad)
  • Outputs 729 landmarks (663 face + 66 tongue) + σ              │
          ▼                                                       │
  3D GNM Gauss-Newton Fitter (876 KB GNM-729 basis)               │
  • 6-DoF rigid head pose + One-Euro stabilization                │
  • Online 48-dim face identity calibration                       │
  • 4-region block-diagonal PCA expression solve (152 dims)       │
  • Bilateral 2-DoF iris gaze + 6-frame baseline                  │
          ▼                                                       │
  Pure-TS OpenXR MLP (2.6 MB TFLite, ~0.35 ms)                    │
  • 383 PCA coeffs → 68 OpenXR channels (incl. 5 tongue)          │
  • EyeLook + Tongue + SelectiveSmoothing + Wink filters          │
          └───────────────────────────┬───────────────────────────┘
                                      ▼
               Unified Three.js WebGPURenderer (Zero WebGL on iOS)
               • Shares a single Metal GPUDevice with Pure WGSL inference
               • 60 Hz in Turbo 60 · 30 Hz in GNM HQ · Automatic WebGL2 fallback
```

### How the Models Work

1. **Google GNM `glr_head_small` (GNM HQ Mode)**
   - **Input:** `448×448` RGB face crop tracked frame-to-frame with a 20% expansion margin and deadband hysteresis (zero ROI micro-jitter).
   - **Backbone:** Hybrid ConvNet stem + **9-layer Multi-Head Self-Attention Vision Transformer** (`16.6 MB` FP16 weights, `9.24 GFLOPs`).
   - **Output:** **729 dense 2D landmarks** (including 16 iris landmarks and 66 tongue landmarks) plus per-landmark uncertainty variances (`σ`), decoded with Google's exact `unwarp` + `softplus` head in FP32.
   - **3D Fitting & OpenXR Mapping:** A real-time Gauss-Newton fitter (`src/gnm/gnmFitter.ts`) solves 6-DoF head pose, 48-dim face identity, 152-dim regional PCA expressions (capturing 99.74% variance), and bilateral eye gaze against our `876 KB` sliced GNM-729 basis (`public/data/gnm_v4_landmarks.bin`), then a zero-WASM TypeScript MLP (`src/inference/openxrMapper.ts`) maps the 383-dim PCA vector into all **68 Khronos OpenXR channels** (63 facial + 5 tongue).

2. **MediaPipe Face Landmarker (Turbo 60 Mode)**
   - **Input:** `256×256` face crop (`~0.15 GFLOPs`, **60× lighter** than `glr_head_small`), self-hosted under `public/mediapipe/` (`face_landmarker.task` + WASM runtime — zero external CDN calls, fully COEP-safe).
   - **Execution:** Runs via **WASM SIMD XNNPACK** on iOS Safari (`delegate: 'CPU'`) in **~8.1 ms/frame**, leaving the Apple Metal GPU completely cool and dedicated to 60 Hz Three.js `WebGPURenderer` avatar animation.
   - **Mapping:** Directly maps all 52 ARKit blendshapes + the 4×4 `facialTransformationMatrix` + eye gaze onto the same 68-channel OpenXR rig (`src/inference/mediapipeTracker.ts`) with identical mirror mode, Zero Pose calibration, and One-Euro head stabilization.

---

## Optimization Journey & iPhone 16 Pro Benchmarks

All numbers below were measured on a real **iPhone 16 Pro (Apple A18 Pro, iOS 18.7, Safari 27.2)** using hardware WebGPU `timestamp-query` profiling and 35–60 second continuous soak tests.

![iPhone 16 Pro Optimization Progression](docs/images/iphone16pro_benchmarks.png)

### Key Engineering Optimizations

| Stage | What Changed | iPhone 16 Pro Cold | iPhone 16 Pro Sustained (20–60s) | Outcome |
| --- | --- | --- | --- | --- |
| **1. Early LiteRT / ORT WASM** | Initial FP32/FP16 CPU WASM prototype (`SharedArrayBuffer` + `coi-serviceworker.js`) | ~185 ms (~5 FPS) | ~190 ms (~5 FPS) | Proved end-to-end 729-pt + OpenXR pipeline; CPU SIMD hit 128-bit FP32 math floor. |
| **2. ORT WebGPU FP16** | Converted TFLite → custom 209-node FP16 ONNX (`scripts/convert_glr_to_onnx.py`) with fused `LayerNormalization`, native `Gelu`, FP32 decode head, GPU RGBA normalization, and memory leak / `computeCommandEncoder` crash fixes | 31.2 ms (30 FPS) | 88–136 ms (8–11 FPS) | 6× faster cold start; eliminated 30s iOS Safari OOM crashes. |
| **3. Pure WGSL v1–v3** | Replaced ONNX Runtime + WASM entirely on WebGPU `shader-f16` devices with a static-graph Pure WGSL engine (`scripts/export_wgsl_model.py`, `src/inference/wgsl/`): 1 GPU command buffer, 1 compute pass, 8.7 KB readback, `BM=32/64` native `vec4<f16>` GEMM, 4-row Q-tiled `glr_mha_f16` (`2.05 → 1.14 ms`), single-pass `glr_layernorm_f16` (`0.75 → 0.28 ms`), plus fixed an MHA shared-memory barrier race that caused static-image drift | 15.4–20.4 ms (30 FPS) | 75–79 ms (12–13 FPS) | Eliminated WASM + ORT dispatch overhead completely; static-frame accuracy locked flat (`σ` variance = `0.000`). |
| **4. Unified WebGPU 3D** | Upgraded `OpenXRAvatarScene` to Three.js `WebGPURenderer` sharing a **single Metal `GPUDevice`** with WGSL inference (zero WebGL/ANGLE context on iOS, automatic `WebGL2` fallback elsewhere) | 20.6 ms (30 FPS) | 75.0 ms (13 FPS) | 1,061/1,061 valid frames, zero WebGL contention, zero crashes. |
| **5. Pure WGSL v5 (Fused)** | Zero-CPU-readback `copyExternalImageToTexture` (`0.75 → 0.51 ms` stem conv) + Flash-Conv fusion of `op[1]+op[2]` (`glr_fused_pw32_dw3x3_s2`), eliminating the 19.3 MB intermediate tensor & 38.5 MB/frame LPDDR5 traffic | **15.5 ms GPU** (30 FPS) | **63.8 ms** (~15 FPS) | -19 MB VRAM, -15% throttled latency, `σ = 0.0040` locked across 769/769 frames. |
| **6. MediaPipe Turbo 60** | Added self-hosted MediaPipe Face Landmarker on WASM SIMD XNNPACK (`~0.15 GFLOPs`) + 60 Hz WebGPU avatar rendering + one-tap mode switcher | **8.17 ms** (60 FPS) | **8.08 ms** (**50–60 FPS**) | **3,006 / 3,006 valid frames over 60s with 0% thermal throttling!** |

### Why GNM HQ Slows Down at 20s While Turbo 60 Never Throttles

Hardware soak profiling across 6 engine generations revealed an important Apple Silicon / Safari reality:
- Running `9.24 GFLOPs/frame` continuously on iOS Safari WebGPU (which has no CoreML / Apple Neural Engine access and does not yet expose WebGPU `subgroups`) hits Apple A18 Pro's **~20-second CLPC peak-power window**, stepping GPU clocks down ~3.7× (`~1.47 GHz → ~390 MHz`).
- **MediaPipe Turbo 60** requires **60× fewer FLOPs (`0.15 GFLOPs`)** and runs on CPU WASM SIMD XNNPACK at ~8.1 ms with minimal power draw, so it stays locked at 30–60 FPS indefinitely while **GNM HQ** stays one tap away whenever you want full 729-point + tongue tracking.

---

## Visual Progress Snapshots

### Early Prototype (`LiteRT · WASM`, 1,293 ms/frame)
First working browser milestone proving 729-point GNM inference, 3D Gauss-Newton fitting, and 68-channel OpenXR rig control before WebGPU / Pure WGSL / stylized character upgrades:

![Early LiteRT WASM Prototype](docs/images/progress_early_litert_wasm.png)

### Final Release (`Pure WGSL v5` + `MediaPipe Turbo 60` + Cross-Platform 3D Renderer + Stylized OpenXR Cast)
Shown at top of this README: zero-backend dual-mode tracking across Windows, macOS, Linux, Android, and iOS with real-time landmark overlay, 60 Hz hardware-accelerated 3D rendering, and 4 stylized 3D OpenXR characters.

---

## Native Desktop App (TensorRT 11.5 · Full-Size GNM v4.0 Models)

For desktop NVIDIA GPUs (including **4 GB laptop GPUs** like the RTX 3050), this repo also includes **GNM-Native Avatar Studio** ([`native/README.md`](native/README.md)) — a native **PySide6 + ModernGL PBR + TensorRT 11.5** desktop app running Google's full-size **`gmr_head`** (~1.79 GB) and **`glr_head_large`** (~1.51 GB) models with **ONNX opset-23 FlashAttention** and **GPU-calibrated SmoothQuant INT8**, plus direct **383-PCA + 253-ID** driving of Google's official `gnm_head.npz` mesh:

![GNM-Native Studio running GNM Head 383-PCA with TensorRT 11.5](docs/images/native_studio_gnm_head.png)

| Full-Size Model (RTX 3050 4 GB) | FP16 Baseline | FP16 + FlashAttention | SmoothQuant INT8 + Flash | Accuracy vs. TFLite FP32 |
| --- | --- | --- | --- | --- |
| **`gmr_head`** (252×252 · Direct 3D) | 26.2 ms (38.1 FPS) | 19.5 ms (51.3 FPS) | **16.5 ms (60.7 FPS)** · 634 MB | OpenXR MAE `0.004`, cos `0.9994` |
| **`glr_head_large`** (448×448 · 729 pts) | 99.5 ms (10.0 FPS) | 59.0 ms (17.0 FPS) | **45.5 ms (22.0 FPS)** · 540 MB | Mean `0.47 px` (p95 `1.51 px`) |

See **[`native/README.md`](native/README.md)** for the full TFLite → ONNX → FlashAttention → SmoothQuant INT8 conversion guide, architecture diagram, RTX 3050 benchmark progression chart, and setup instructions.

---

## Use as a Library (`gnm-js` & `gnm-js/core`)

`gnm-js` is packaged as a reusable TypeScript/ESM SDK with two entrypoints so you can plug real-time client-side face tracking into **any 3D character** and feed **any input** (`<video>`, webcam, WebRTC stream, `<img>`, `<canvas>`, or `ImageBitmap`):

| Entrypoint | Includes Three.js? | Best For |
| --- | --- | --- |
| `gnm-js` (`src/index.ts`) | Peer (`three >= 0.160`) | Driving any custom Three.js `.glb` character with `GnmTracker` + `OpenXRAvatarDriver` (or the turn-key `OpenXRAvatarScene`) |
| `gnm-js/core` (`src/core.ts`) | **No (zero Three.js)** | Headless tracking for Babylon.js, PlayCanvas, React Three Fiber, Godot/Unity WebGL bridges, or WebSocket/WebRTC streaming |

### 1. Drive Your Own Three.js 3D Character

`OpenXRAvatarDriver` attaches directly to any `THREE.Object3D` in your own Three.js scene and automatically binds:
- **Khronos OpenXR 68** blendshapes (`JawDrop`, `LipCornerPullerL`, `TongueOut`, …)
- **Apple ARKit 52 / Ready Player Me / Blender Faceit** blendshapes (`jawOpen`, `mouthSmileLeft`, `eyeBlinkLeft`, `tongueOut`, … via `arkitAutoMap: true`)
- **Custom rigs** via `blendshapeMap` and `bones` overrides (`neckBase`, `neckMid`, `head`, `leftEye`, `rightEye`)

```ts
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { GnmTracker, OpenXRAvatarDriver, openCameraStream } from 'gnm-js';

// 1. Load your own rigged .glb character (OpenXR 68, ARKit 52, Ready Player Me, or custom)
const gltf = await new GLTFLoader().loadAsync('/my-character.glb');
scene.add(gltf.scene);

const driver = new OpenXRAvatarDriver(gltf.scene, {
  mirror: true,
  arkitAutoMap: true, // auto-maps ARKit 52 / Ready Player Me names to OpenXR 68
  // Optional overrides for custom bone/morph names:
  // bones: { head: 'Head', leftEye: 'LeftEye', rightEye: 'RightEye' },
  // blendshapeMap: { MySmileL: 'LipCornerPullerL', MyJawOpen: 'JawDrop' },
});

// 2. Create tracker ('auto' | 'gnm' | 'turbo') pointing to self-hosted or CDN model assets
const tracker = await GnmTracker.create({
  mode: 'auto',
  assetsBaseUrl: 'https://d-nyamkhuu.github.io/gnm-js/', // or your own './' static path
});

// 3. Stream from webcam (or pass any <video>, <canvas>, <img>, or ImageBitmap)
const cam = await openCameraStream(videoEl, { facingMode: 'user', frameRate: 60 });
const stream = tracker.startStream(videoEl, (frame) => driver.applyFrame(frame));

// 4. Advance smooth pose/blendshape interpolation in your render loop
driver.update(dtSec);
```

### 2. Headless Tracking with Any Input (`gnm-js/core`)

Import from `gnm-js/core` when you want raw 68-channel OpenXR weights, 3D head pose (`headRotVec`), binocular eye gaze, and dense landmarks without pulling in `three`:

```ts
import { GnmTracker, OpenXRIdx, openxrWeightsToRecord } from 'gnm-js/core';

const tracker = await GnmTracker.create({
  mode: 'turbo', // switch anytime via `await tracker.setMode('gnm')`
  assetsBaseUrl: '/assets/gnm/',
});

// Track a single <img>, <video>, <canvas>, or ImageBitmap:
const frame = await tracker.predict(myCanvasOrImage, { staticImage: true });

if (frame.valid) {
  const jawDrop = frame.openxrWeights[OpenXRIdx.JAW_DROP];
  const [rx, ry, rz] = frame.headRotVec;
  const named = openxrWeightsToRecord(frame.openxrWeights); // { JawDrop: 0.42, ... }
}
```

### Complete Runnable Examples & Hosting Assets

- Three.js custom character example: [`examples/custom-threejs-avatar.ts`](examples/custom-threejs-avatar.ts)
- Headless custom input example: [`examples/headless-custom-input.ts`](examples/headless-custom-input.ts)
- **Self-hosting assets:** Copy `public/models/`, `public/data/`, `public/mediapipe/`, and `public/wasm/ort/` to your static server or CDN and pass its base URL as `assetsBaseUrl` (or pass fine-grained overrides via `assetUrls`).
- **Build the ESM library + TypeScript declarations (`dist-lib/`):**
  ```bash
  npm run build:lib
  ```

### Publishing a New Release to npm

The [`.github/workflows/publish-npm.yml`](.github/workflows/publish-npm.yml) workflow automatically typechecks, builds `dist-lib/`, verifies that `gnm-js/core` has zero `three` imports, syncs `package.json` to the git tag version, and publishes to npm with provenance (`--provenance --access public`) whenever a `v*` tag is pushed (prerelease tags like `v0.3.0-beta.1` publish under the `next` dist-tag):

```bash
git tag v0.2.0
git push origin v0.2.0
```

Authentication supports either:
1. **npm Trusted Publishing (OIDC)** configured on npmjs.com for this repository (no secret needed), or
2. Adding an `NPM_TOKEN` automation token under **GitHub Repository Settings → Secrets and variables → Actions**.

You can also run a dry-run (`npm pack --dry-run`) anytime via **Actions → Publish GNM-JS to npm → Run workflow**.

---

## Quick Start

```bash
npm install
npm run dev
```

Build the static demo app (`dist/`) or the reusable ESM library + `.d.ts` declarations (`dist-lib/`):

```bash
npm run build       # Static web app (GitHub Pages / Vercel / Netlify / Cloudflare Pages)
npm run build:lib   # Reusable ESM library + TypeScript types (gnm-js & gnm-js/core)
npm run preview
```

### Opening on a Mobile Phone Camera

Mobile browsers require **HTTPS** for `navigator.mediaDevices.getUserMedia`:
- **GitHub Pages (recommended):** Open https://d-nyamkhuu.github.io/gnm-js/ directly on iOS Safari or Android Chrome.
- **Local LAN testing:** Run `npm run dev` and expose port `5173` over an HTTPS tunnel (e.g., `cloudflared tunnel --url http://127.0.0.1:5173`).

On first load, assets are cached locally via the browser Cache API, and `public/coi-serviceworker.js` enables `Cross-Origin-Isolated` (`SharedArrayBuffer`) on GitHub Pages for multi-threaded WASM SIMD.

---

## Regenerating Derived Assets (Python + `uv`)

Python tooling dependencies are managed with [`uv`](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`). Run `uv sync` once (or let `uv run` auto-provision `.venv`):

1. **Regenerate the 4 stylized 68-OpenXR `.glb` characters (`public/avatars/avatar1.glb`–`avatar4.glb`):**
   ```bash
   uv run scripts/generate_stylized_avatars.py
   ```
2. **Regenerate the Pure WGSL FP16 graph & weights (`public/models/glr_wgsl_plan.json`, `glr_wgsl_fp16.bin`):**
   ```bash
   uv run scripts/export_wgsl_model.py \
     --onnx-fp32 /tmp/glr_head_small_fp32.onnx \
     --onnx-fp16 public/models/glr_head_small_fp16.onnx \
     --tflite /path/to/glr_head_small/model.tflite \
     --out-dir public/models
   ```
3. **Slice `gnm_head.npz` (54 MB) → 876 KB GNM-729 landmark basis (`public/data/gnm_v4_landmarks.bin`):**
   ```bash
   uv run scripts/extract_gnm_729.py \
     --gnm-npz /path/to/gnm_head.npz \
     --glr-metadata /path/to/glr_head_small/metadata.json \
     --mapper-metadata /path/to/gnm_head_pca_to_openxr/metadata.json \
     --out-dir public/data
   ```
4. **Convert Google's `glr_head_small/model.tflite` → optimized FP16 ONNX fallback (`public/models/glr_head_small_fp16.onnx`):**
   ```bash
   # Add `--extra verify` when passing `--verify-images` to compare against LiteRT/TFLite
   uv run --extra verify scripts/convert_glr_to_onnx.py \
     --tflite /path/to/glr_head_small/model.tflite \
     --out-fp32 /tmp/glr_head_small_fp32.onnx \
     --out-fp16 public/models/glr_head_small_fp16.onnx \
     --verify-images public/samples/image_01.jpg public/samples/image_03.jpg
   ```

---

## Attribution & License

- GNM v4.0 models (`google/glr-v4`, `google/gnm-expression-mapper-v4`) and bundled sample media are derived from [google/GNM](https://github.com/google/GNM) (Apache 2.0).
- MediaPipe Face Landmarker (`face_landmarker.task` and `@mediapipe/tasks-vision`) is provided by Google MediaPipe (Apache 2.0).
- Procedural stylized OpenXR characters (`Bloop`, `Ribbit`, `Mochi`, `Zorp`) are generated via `scripts/generate_stylized_avatars.py`.
- This repository is licensed under the license in [LICENSE](./LICENSE).