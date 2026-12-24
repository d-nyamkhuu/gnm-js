# GNM Tracker — Real-Time OpenXR Face Tracking & 3D Avatar Studio

Real-time facial, gaze, and tongue tracking powered by [Google GNM v4.0](https://google.github.io/GNM/prediction/) driving rigged Khronos OpenXR (`XR_ANDROID_face_tracking`, 68 channels) 3D avatars — **100% locally** in the browser (WebGPU / WASM) or natively on desktop NVIDIA GPUs (TensorRT 11.5).

- **Live Browser Demo:** https://d-nyamkhuu.github.io/gnm-tracker/
- **Direct Turbo 60 FPS Mode:** https://d-nyamkhuu.github.io/gnm-tracker/?mode=turbo

![GNM Tracker web app in Turbo 60 mode: Bloop copies the raised brows and open mouth in the camera preview](docs/images/progress_final_turbo60_bloop.png)

*Turbo 60 mode following a 30 fps camera feed of the sample clip.*

---

## Choose Your Path

| Goal | What to Use | Highlights | Guide |
| --- | --- | --- | --- |
| **Try immediately on phone or desktop** | Web Studio (`src/`) | Zero backend · switches live between **GNM HQ** (Pure WGSL, 729 pts + tongue) and **Turbo 60** (50–60 FPS, zero throttling on iPhone 16 Pro) | [Quick Start](#quick-start-web-app) |
| **Drive your own 3D character in JS/TS** | `gnm-tracker` & `gnm-tracker/core` SDK | Works with Three.js (OpenXR 68 + ARKit 52 auto-map) or headless with any engine (`gnm-tracker/core`, zero Three.js) | [Use as an SDK](#use-as-a-typescript-sdk) |
| **Run full-size models natively on NVIDIA GPU** | Native Desktop App & Python SDK (`native/`) | PySide6 + ModernGL + **TensorRT 11.5** (`gmr_head` at about **60 FPS**, `glr_head_large` at about **21 FPS**) + headless `gnm_tracker` Python SDK + **383-PCA GNM Head** | [`native/README.md`](native/README.md) |

---

## Quick Start (Web App)

**Prerequisites:** Node.js 18+ and npm.

```bash
npm install
npm run dev
```

Open the local URL printed by Vite. To test on a **mobile phone camera**, browsers require **HTTPS**:
- Use the hosted demo at https://d-nyamkhuu.github.io/gnm-tracker/, or
- Tunnel your dev server with `cloudflared tunnel --url http://127.0.0.1:5173`.

Build commands:

```bash
npm run build         # Static web app -> dist/
npm run build:lib     # Reusable ESM SDK + .d.ts types -> dist-lib/
npm test              # All tests below
npm run test:sdk      # Tracker, fitter and avatar-driver regressions (no GPU or camera needed)
npm run test:avatars  # Verify all 4 .glb avatars across 68 direct + 68 mirrored channels
npm run test:types    # Build the SDK and typecheck a consumer project against it
```

---

## Use as a TypeScript SDK

```bash
npm install gnm-tracker three   # leave out three if you only use gnm-tracker/core
```

`gnm-tracker` ships two ESM entrypoints so you can plug client-side tracking into any 3D app and feed any `<video>`, webcam, WebRTC stream, `<img>`, `<canvas>`, or `ImageBitmap`:

| Entrypoint | Peer Dependency | Best For |
| --- | --- | --- |
| `gnm-tracker` ([`src/index.ts`](src/index.ts)) | `three >= 0.160` | Driving custom Three.js `.glb` avatars via `OpenXRAvatarDriver` (auto-maps OpenXR 68 and ARKit 52 / Ready Player Me) |
| `gnm-tracker/core` ([`src/core.ts`](src/core.ts)) | None (zero Three.js) | Headless 68-channel OpenXR weights, 3D pose, and landmarks for Babylon.js, PlayCanvas, R3F, or WebSocket streaming |

### Drive a Custom Three.js `.glb` Character

```ts
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { GnmTracker, OpenXRAvatarDriver, openCameraStream } from 'gnm-tracker';

const gltf = await new GLTFLoader().loadAsync('/my-character.glb');
scene.add(gltf.scene);

const driver = new OpenXRAvatarDriver(gltf.scene, {
  mirror: true,
  arkitAutoMap: true, // auto-maps ARKit 52 / Ready Player Me names to OpenXR 68
});

const tracker = await GnmTracker.create({
  mode: 'auto', // 'auto' | 'gnm' | 'turbo'
  assetsBaseUrl: 'https://d-nyamkhuu.github.io/gnm-tracker/', // or self-hosted static path
});

const cam = await openCameraStream(videoEl, { facingMode: 'user', frameRate: 60 });
const stream = tracker.startStream(videoEl, (frame) => driver.applyFrame(frame));

// In your render loop:
driver.update(dtSec);

// When done:
stream.stop();
cam.stop();
await tracker.dispose();
```

Neck, head and eye bones are found by name (Mixamo, Ready Player Me, Character Creator and similar). Check `driver.stats`, and pass `bones: { head: 'MyHeadBone' }` for other rigs.

### Headless Tracking (`gnm-tracker/core`)

```ts
import { GnmTracker, OpenXRIdx, openxrWeightsToRecord } from 'gnm-tracker/core';

const tracker = await GnmTracker.create({ mode: 'turbo', assetsBaseUrl: '/assets/gnm/' });
const frame = await tracker.predict(myCanvasOrImage, { staticImage: true });

if (frame.valid) {
  const jawDrop = frame.openxrWeights[OpenXRIdx.JAW_DROP];
  const [rx, ry, rz] = frame.headRotVec;
  const named = openxrWeightsToRecord(frame.openxrWeights);
}
```

Things to know:

- **Frames are yours to keep.** Each result has its own arrays.
- **Photos are independent.** With `staticImage: true`, nothing carries over from earlier photos or a stream except Zero Pose (`tracker.calibrateNeutral()`). The next stream frame starts tracking afresh.
- **New people are recalibrated.** In `'gnm'` mode the face shape is learned from the first 45 frames, and again when a different face appears. Call `tracker.reset()` when you switch sources yourself.
- **GPU failures recover.** Tracking restarts on a new WebGPU device, then on CPU WASM. `onBackendChange` tells you when that happens.

See runnable examples in [`examples/custom-threejs-avatar.ts`](examples/custom-threejs-avatar.ts) and [`examples/headless-custom-input.ts`](examples/headless-custom-input.ts). To self-host model assets, copy `public/models/`, `public/data/`, `public/mediapipe/`, and `public/wasm/ort/` to your static server and pass its URL as `assetsBaseUrl`.

---

## Use as a Native Python SDK (`gnm_tracker`)

If you are building a Python pipeline (OpenCV, PyTorch, Blender, Unreal/Maya bridge, or WebSocket/OSC streamer) on an NVIDIA GPU, install the Python package with `uv add "gnm-tracker[all]"` and run `uv run gnm-tracker setup` once to download a model and build its engine:

```python
from gnm_tracker import GnmTrtTracker, OpenXRIdx

with GnmTrtTracker(mode="gmr") as tracker:
    frame = tracker.predict("photo.jpg")
    print(frame.openxr_weights[OpenXRIdx.JAW_DROP], frame.head_rotvec, frame.openxr_dict())

    for f in tracker.stream(0, max_frames=120):  # live webcam (MJPG) or video path
        pass

    tracker.set_mode("glr")  # hot-swap to 729-point glr_head_large
```

See the full runnable example in [`native/examples/headless_tracking.py`](native/examples/headless_tracking.py) and setup instructions in [`native/README.md`](native/README.md).

---

## Included 3D Avatars

Both the web app and native desktop app share **4 original procedural stylized OpenXR characters** (~2.4 MB each, glTF 2.0 sparse morph compression, full 68 channels + 5-joint skeleton) and accept any custom OpenXR `.glb` file:

![Stylized OpenXR Cast: Bloop, Ribbit, Mochi, and Zorp](docs/images/stylized_cast_showcase.png)

| Character | File | Rig & Design Highlights |
| --- | --- | --- |
| **Bloop** | `public/avatars/avatar1.glb` | Mint-teal monster · curved ivory horns, buck teeth, bushy brows, purple hoodie |
| **Ribbit** | `public/avatars/avatar2.glb` | Frog prince · golden eyes with brow-clearance dome, metallic crown, long stretchy tongue |
| **Mochi** | `public/avatars/avatar3.glb` | Ginger cat · tufted ears, whiskers, kitty fangs, emerald eyes, collar & gold bell |
| **Zorp** | `public/avatars/avatar4.glb` | Lavender alien · glowing cyan antennae, pointed ears, electric-blue eyes, spacesuit |

The web app also has two Santas built on Google's GNM head, with the same 68 channels. They are larger files and take longer to draw than the four above, so they suit computers better than phones:

| Character | File | Design |
| --- | --- | --- |
| **Santa** | `public/avatars/santa-cartoon.glb` (5.3 MB) | Big round eyes, round nose, rosy cheeks |
| **Real Santa** | `public/avatars/santa.glb` (7.2 MB) | Google's face, older, with wrinkles and gold glasses |

The desktop app builds both directly from the GNM head, with more hair and all 383 expression values.

The native desktop app additionally supports Google's official **GNM Head (383-PCA)** (`v4_0/gnm_head.npz`, 17,821 vertices) driven directly from all 383 PCA expression coefficients and 253-dim tracked identity:

![GNM Tracker desktop app running GNM Head 383-PCA on RTX 3050](docs/images/native_studio_gnm_head.png)

---

## Performance Snapshot

| Platform & Engine | Model | Warm Latency | Sustained FPS | Key Technique |
| --- | --- | ---: | ---: | --- |
| **iPhone 16 Pro (Safari)** | `glr_head_small` (GNM HQ) | 15.5 ms | ~15 FPS *(20s clamp)* | Pure WGSL v5 fused compute pass, zero WASM |
| **iPhone 16 Pro (Safari)** | MediaPipe Turbo 60 | 8.1 ms | **50–60 FPS** *(0% drop)* | 0.15 GFLOPs WASM SIMD + 60 Hz WebGPU 3D |
| **RTX 3050 Laptop 4 GB (Native)** | `gmr_head` (Direct 3D) | 16.5 ms | **~60 FPS** *(engine adds ~650 MB VRAM)* | TensorRT 11.5 FlashAttention + SmoothQuant INT8 |
| **RTX 3050 Laptop 4 GB (Native)** | `glr_head_large` (729 pts) | 45.5 ms | **~21 FPS** *(engine adds ~610 MB VRAM)* | TensorRT 11.5 FlashAttention + SmoothQuant INT8 |

---

## Documentation

Organized into task-oriented **How-to Guides** and architectural **Explanations**:

- **How-to Guides & Reference**
  - [Native TensorRT Desktop App — Setup, Conversion, Run & CLI Reference](native/README.md)
  - [Asset Regeneration, Avatar Testing & Publishing to npm and PyPI](docs/asset-pipeline.md)
- **Architecture & Optimization Explanations**
  - [Browser WebGPU (Pure WGSL v5) & iPhone 16 Pro Thermal Analysis](docs/web-architecture.md)
  - [TensorRT 11.5 Conversion, FlashAttention Fusion & SmoothQuant INT8 Ablation](docs/tensorrt-optimization.md)

---

## Attribution & License

- GNM v4.0 models (`google/gnm-v4`, `google/glr-v4`, `google/gmr-v4`, `google/gnm-expression-mapper-v4`) and bundled sample media are derived from [google/GNM](https://github.com/google/GNM) (Apache 2.0).
- MediaPipe Face Landmarker (`face_landmarker.task` and `@mediapipe/tasks-vision`) is provided by Google MediaPipe (Apache 2.0).
- Procedural stylized OpenXR characters (`Bloop`, `Ribbit`, `Mochi`, `Zorp`) are generated via [`scripts/generate_stylized_avatars.py`](scripts/generate_stylized_avatars.py).
- The two Santas are derived from Google's GNM head and generated via [`scripts/generate_santa_avatars.py`](scripts/generate_santa_avatars.py).
- Licensed under [LICENSE](./LICENSE).
