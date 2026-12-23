# Browser WebGPU Architecture & iPhone 16 Pro Thermal Analysis

This document explains how the zero-backend browser studio (`src/`) achieves real-time tracking across mobile and desktop browsers, why **GNM HQ** throttles after 20 seconds on iPhone 16 Pro, and why **MediaPipe Turbo 60** runs at 50–60 FPS indefinitely.

> Looking to run the web app or embed `gnm-js` in your project? See the [Root README](../README.md).

---

## Dual-Mode Zero-Backend Architecture

Users can switch with one tap between two complementary client-side engines driving the exact same 68-channel OpenXR rig:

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

### How Each Mode Works
1. **GNM HQ (`glr_head_small`, 9.24 GFLOPs):** Runs a hybrid ConvNet stem + 9-layer Vision Transformer (`16.6 MB` FP16 weights) in a single static Pure WGSL compute pass on WebGPU `shader-f16` devices. A vectorized TypeScript Gauss-Newton fitter (`src/gnm/gnmFitter.ts`) solves head pose, 48-dim identity, 152-dim regional PCA expressions (99.74% variance), and bilateral eye gaze against our 876 KB sliced GNM-729 basis (`public/data/gnm_v4_landmarks.bin`), and a pure-TS MLP (`src/inference/openxrMapper.ts`) maps the 383-dim PCA vector into all 68 OpenXR channels (including 5 tongue channels).
2. **MediaPipe Turbo 60 (0.15 GFLOPs):** Runs a self-hosted `face_landmarker.task` via WASM SIMD XNNPACK (zero CDN calls, fully COEP-safe) in **~8.1 ms/frame**, leaving the Apple Metal GPU cool and dedicated to 60 Hz Three.js `WebGPURenderer` animation.

---

## iPhone 16 Pro Benchmarks & Thermal Clamp Analysis

All measurements were recorded on a real **iPhone 16 Pro (Apple A18 Pro, iOS 18.7, Safari 27.2)** using hardware WebGPU `timestamp-query` profiling across 35–60 second continuous soak runs.

![Pure WGSL cuts cold latency 12x, but only Turbo 60 avoids iOS thermal throttling](images/iphone16pro_benchmarks.png)

| Stage | Key Optimization | Cold Peak (0–20s) | Sustained (20–60s) | Outcome |
| --- | --- | ---: | ---: | --- |
| **1. ORT CPU WASM (FP32)** | Initial CPU prototype (`SharedArrayBuffer` + COEP) | 185.0 ms (~5 FPS) | 190.0 ms (~5 FPS) | Proved end-to-end 729-pt + OpenXR pipeline; hit 128-bit SIMD floor |
| **2. ORT WebGPU FP16** | Custom 209-op FP16 ONNX with fused `LayerNormalization`, native `Gelu`, FP32 decode head, leak fixes | 31.2 ms (30 FPS) | 118.0 ms (8–11 FPS) | 6× faster cold start; eliminated 30 s iOS Safari OOM crashes |
| **3. Pure WGSL v1** | Replaced ONNX Runtime + WASM with a 1-pass static Pure WGSL engine (`vec4<f16>` GEMM, 4-row Q-tiled MHA, single-pass LayerNorm) | 22.0 ms (30 FPS) | 79.0 ms (12–13 FPS) | Zero WASM/ORT dispatch overhead; static-frame variance locked to `0.000` |
| **4. Pure WGSL v4 + WebGPU 3D** | Upgraded `OpenXRAvatarScene` to Three.js `WebGPURenderer` sharing one Metal `GPUDevice` with WGSL inference | 20.6 ms (30 FPS) | 75.0 ms (13 FPS) | 1,061 / 1,061 valid frames, zero WebGL/ANGLE contention |
| **5. Pure WGSL v5 (Fused)** | Zero-CPU-readback `copyExternalImageToTexture` + Flash-Conv fusion (`op[1]+op[2]`), removing 19.3 MB intermediate tensor | **15.5 ms** (30 FPS) | **63.8 ms** (~15 FPS) | -19 MB VRAM, -15% sustained latency, `σ = 0.0040` across 769/769 frames |
| **6. MediaPipe Turbo 60** | Self-hosted 0.15 GFLOPs WASM SIMD tracker + 60 Hz WebGPU avatar renderer | **8.2 ms** (60 FPS) | **8.1 ms** (**50–60 FPS**) | **3,006 / 3,006 valid frames over 60 s with 0% thermal throttling** |

### Why GNM HQ Slows Down at 20s While Turbo 60 Never Throttles
- Running **9.24 GFLOPs/frame** continuously on iOS Safari WebGPU (which has no CoreML / Apple Neural Engine access and does not expose WebGPU `subgroups`) exhausts Apple A18 Pro's **~20-second CLPC peak-power window**, stepping GPU clocks down ~3.7× (`~1.47 GHz → ~0.39 GHz`).
- **MediaPipe Turbo 60** requires **60× fewer FLOPs (`0.15 GFLOPs`)** on CPU WASM SIMD at ~8.1 ms with minimal power draw, sustaining 50–60 FPS indefinitely while **GNM HQ** stays one tap away whenever full 729-point + tongue tracking is needed.

---

## Visual Progression: Early Prototype vs. Final Release

### Early Prototype (`LiteRT · WASM`, 1,293 ms/frame)
First browser milestone proving 729-point GNM inference, 3D Gauss-Newton fitting, and 68-channel OpenXR rig control before WebGPU, Pure WGSL, and stylized characters:

![Early LiteRT WASM Prototype](images/progress_early_litert_wasm.png)

### Final Release (`Pure WGSL v5` + `MediaPipe Turbo 60` + Stylized OpenXR Cast)
Shown at the top of the [Root README](../README.md): zero-backend dual-mode tracking across Windows, macOS, Linux, Android, and iOS with real-time landmark overlay and 60 Hz hardware-accelerated 3D rendering.
