# GNM-Native Avatar Studio (TensorRT 11.5 · Desktop)

High-performance native desktop avatar studio (**PySide6 + ModernGL OpenGL 3.3 PBR + NVIDIA TensorRT 11.5**) running Google's **full-size GNM v4.0 models** (`gmr_head` and `glr_head_large`) locally on a **4 GB Laptop GPU** (tested on **RTX 3050 Laptop 4 GB, CC 8.6**).

Unlike the browser demo (which runs the compact `glr_head_small` model in WebGPU), the native app runs Google's ~1.5–1.8 GB flagship models with **ONNX opset-23 FlashAttention** and **GPU-calibrated SmoothQuant INT8** — hitting **60.7 FPS (16.48 ms)** on `gmr_head` and **22.0 FPS (45.47 ms)** on `glr_head_large` while using only **~1.55–1.59 GB VRAM**.

![GNM-Native Studio running GNM Head 383-PCA with gmr_head SmoothQuant INT8](../docs/images/native_studio_gnm_head.png)

---

## Highlights & Capabilities

- **Two Full-Size GNM v4.0 Models (Hot-Swappable at Runtime):**
  - **`gmr_head` (Direct 3D Regression, 252×252):** Directly predicts the full **383-dim PCA expression vector**, **253-dim face identity**, 6-DoF head/neck pose, and bilateral eye rotations in a single forward pass — **60.7 FPS** (`16.48 ms`) in SmoothQuant INT8 + FlashAttention.
  - **`glr_head_large` (729 Dense Landmarks + Tongue, 448×448):** Predicts 729 2D landmarks (663 face + 66 tongue) with per-point uncertainty variances (`σ`), solved in real time by our vectorized NumPy Gauss-Newton 3D fitter (`~4.9 ms`) — **22.0 FPS** (`45.47 ms`) in SmoothQuant INT8 + FlashAttention, with live 729-point + pink tongue PIP overlay.
- **Direct 383-PCA Parametric Head + 4 Stylized OpenXR Avatars:**
  - **GNM Head (383-PCA):** Directly evaluates Google's official `v4_0/gnm_head.npz` (17,821 vertices, Apache 2.0) from all 383 PCA expression coefficients + optional 253-dim tracked identity + 4-joint LBS (`neck`, `head`, `left_eye`, `right_eye`) — completely bypassing the 383 → 68 OpenXR blendshape bottleneck.
  - **Stylized OpenXR Cast (`Bloop`, `Ribbit`, `Mochi`, `Zorp`) + Custom `.glb` Loader:** Full 68-channel `XR_ANDROID_face_tracking` rigs with 4× MSAA PBR rendering.
- **Zero-Blocking Webcam Capture & Low Latency:**
  - Explicit `MJPG` fourcc negotiation + background `_AsyncCameraReader` thread so DirectShow `cap.read()` overlaps with TensorRT inference, with live `Cam Wait` telemetry.
  - Strict CUDA thread affinity (`TrackerWorker` QThread) + independent 60–90 Hz OpenGL 3.3 render loop.

![GNM-Native Studio running glr_head_large 729-point tracker with Ribbit](../docs/images/native_studio_glr_ribbit.png)

---

## Architecture

```
            Webcam (Async MJPG Reader) / Video / Photo
                              │
                              ▼
         FaceRoiTracker (YuNet ONNX + Haar Fallback)
         • 252×252 replicate pad (gmr_head)
         • 448×448 constant pad  (glr_head_large)
         • Deadband hysteresis (zero micro-jitter)
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
   GmrTrtEngine (TensorRT 11.5)    GlrTrtEngine (TensorRT 11.5)
   • gmr_head_sq_int8_flash        • glr_head_large_sq_int8_flash
   • 16.48 ms (60.7 FPS)           • 45.47 ms (22.0 FPS)
   • Direct 383-PCA + 253-ID       • 729 2D landmarks + variances
   • 6-frame neutral eye gaze      • Vectorized GNM 3D Fitter (~4.9 ms)
              │                               │
              └───────────────┬───────────────┘
                              │
              ┌───────────────┴───────────────┐
              ▼ (Direct 383-PCA + 253-ID)     ▼ (68 OpenXR Blendshapes)
   GnmHeadMeshDriver               OpenXRExpressionMapper (NumPy MLP, ~0.24 ms)
   • Google v4_0/gnm_head.npz      • OpenXRSignalPostprocessor (EyeLook/Tongue/Wink)
   • 17,821 verts + 4-joint LBS    • OpenXRAvatarDriver (Bloop/Ribbit/Mochi/Zorp/.glb)
   • Exact screen-space mirror                │
              └───────────────┬───────────────┘
                              ▼
         ModernGLAvatarRenderer (OpenGL 3.3 Core · 4× MSAA)
         • 3-point PBR studio lighting + ACES tone mapping
         • 60–90 Hz smooth interpolation decoupled from tracker
```

---

## RTX 3050 Laptop (4 GB) Benchmarks

All numbers measured on an **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM, Ampere CC 8.6)** using native TensorRT 11.5 `execute_async_v3` + CUDA streams (`native/scripts/benchmark_gmr.py`), verified against official `ai_edge_litert` FP32 TFLite outputs.

![RTX 3050 Laptop TensorRT 11.5 Optimization Progression](../docs/images/rtx3050_tensorrt_benchmarks.png)

### `gmr_head` (252×252 · Direct 3D Regression)

| Engine Variant | Latency | Warm FPS | Soak FPS | Engine Size | GPU VRAM | Accuracy vs. TFLite FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| TFLite CPU (`ai_edge_litert` XNNPACK ref) | 2,264–5,350 ms | 0.2–0.4 FPS | — | 1,785.9 MB | — | Reference |
| Mixed-Precision FP16 (`gmr_head_fp16.engine`) | 26.22 ms | 38.1 FPS | 38.0 FPS | 897.2 MB | 1,701 MB | Cosine `0.99996–1.00000` |
| FP16 + FlashAttention (`gmr_head_fp16_flash.engine`) | 19.49 ms | 51.3 FPS | 49.9 FPS | 896.4 MB | 1,699 MB | Cosine `0.99995–1.00000` |
| **SmoothQuant INT8 + Flash (`gmr_head_sq_int8_flash.engine`)** | **16.48 ms** | **60.7 FPS** | **61.6 FPS** | **633.9 MB** | **1,592 MB** | **OpenXR 68-ch MAE `0.0038–0.0045`, cos `0.9991–0.9996`** |

### `glr_head_large` (448×448 · 729 Dense Landmarks + Tongue)

| Engine Variant | Latency | Warm FPS | Engine Size | GPU VRAM | Accuracy vs. TFLite FP32 |
| --- | ---: | ---: | ---: | ---: | --- |
| TFLite CPU (`ai_edge_litert` XNNPACK ref) | 9,652–11,264 ms | 0.09 FPS | 1,514.2 MB | — | Reference |
| Mixed-Precision FP16 (`glr_head_large_fp16.engine`) | 99.50 ms | 10.0 FPS | 759.2 MB | 1,643 MB | Mean `0.40 px` (448×448) |
| FP16 + FlashAttention (`glr_head_large_fp16_flash.engine`) | 58.97 ms | 17.0 FPS | 759.8 MB | 1,641 MB | Mean `0.39–0.41 px` |
| **SmoothQuant INT8 + Flash (`glr_head_large_sq_int8_flash.engine`)** | **45.47 ms** | **22.0 FPS** | **539.8 MB** | **1,550 MB** | **Mean `0.47–0.52 px` (p95 `1.51 px`)** |

---

## Model Conversion & TensorRT 11.5 Optimizations

Google releases `gmr_head` (~1.79 GB) and `glr_head_large` (~1.51 GB) as **JAX-exported FP32 TFLite FlatBuffers** containing decomposed LayerNorms and multi-head attention subgraphs. Converting and optimizing them cleanly for a 4 GB GPU required four deliberate stages:

### 1. TFLite → FP32 ONNX with Fused `LayerNormalization`
- **Scripts:** [`native/scripts/convert_gmr_to_onnx.py`](scripts/convert_gmr_to_onnx.py), [`native/scripts/convert_and_build_glr_large.py`](scripts/convert_and_build_glr_large.py)
- Reads the >1.5 GB FlatBuffer via zero-copy `mmap` (`TfliteMmapReader`) to stay well within laptop RAM limits, writing external `.onnx.data` weights.
- Detects and fuses decomposed TFLite LayerNorm subgraphs (`Mean → Sub → SquaredDifference → Mean → Add(eps) → Rsqrt → Mul → Mul(gamma) → Add(beta)`) into native ONNX `LayerNormalization` (**78** fused in `gmr_head`, **64** fused in `glr_head_large`).
- Verified against `ai_edge_litert`: `gmr_head` max error `9.15e-5`; `glr_head_large` mean landmark error `0.00013–0.00015 px`.

### 2. Strongly-Typed Mixed-Precision FP16
- **Script:** [`native/scripts/build_trt_gmr.py`](scripts/build_trt_gmr.py)
- **TensorRT 11.5 is strictly strongly-typed** (legacy `BuilderFlag.FP16`, `BuilderFlag.INT8`, and `IInt8EntropyCalibrator2` are removed). Precision must be encoded directly via ONNX tensor dtypes and explicit `QuantizeLinear`/`DequantizeLinear` (Q/DQ) nodes.
- Keeps the heavy ViT backbone and cross-attention decoder in **FP16**, while explicitly preserving the final regression heads (`fc_indices[-4:]` for GMR, `[-2:]` for GLR) and 6D-rotation / `unwarp` / `softplus` decode math in **FP32** so pose and coordinates never suffer FP16 quantization jitter.

### 3. ONNX Opset-23 FlashAttention Fusion (`+34%` to `+70%` FPS)
- **Script:** [`native/scripts/fuse_flash_attention.py`](scripts/fuse_flash_attention.py)
- Matches both JAX→TFLite multi-head attention patterns:
  - **14-node pattern** (with 4D↔3D `Reshape`s around BMMs) in `glr_head_large` → **33 / 35** attention blocks fused.
  - **8-node pattern** (direct 4D BMMs) in `gmr_head` → **43 / 43** attention blocks fused.
- Rewrites each block into a single standard ONNX opset-23 `Attention` node (`scale=1.0`, `is_causal=0`, because `1/sqrt(d)` is already pre-baked into the query projection).
- TensorRT 11.5 automatically lowers opset-23 `Attention` to native Ampere **FlashAttention (`_gemm_mha_v2`)** kernels — cutting `glr_head_large` from **99.5 → 59.0 ms** (`1.69×` faster) and `gmr_head` from **26.2 → 19.5 ms** (`1.35×` faster) with identical accuracy.

### 4. GPU-Calibrated SmoothQuant INT8 (`+19%` to `+30%` more FPS, `-30%` engine size)
- **Script:** [`native/scripts/build_smoothquant_int8.py`](scripts/build_smoothquant_int8.py)
- Four key engineering lessons on TensorRT 11.5 + ViT quantization:
  1. **GPU-side per-channel calibration:** CPU ONNX Runtime calibration stalls on 1.7 GB ViT models. Instead, we instrument the FP16 FlashAttention graph with lightweight `Abs → ReduceMax` outputs and run 96 real face frames directly on the RTX 3050 in **3–11 seconds**, immediately revealing severe per-channel activation outliers (up to **`80.1×`** max/median ratio on `gmr_head` and **`115×`** on `glr_head_large`).
  2. **SmoothQuant (`α = 0.5`) with zero-overhead LayerNorm folding:** Migrates activation outlier difficulty from activations into weights via `s_j = max(|X_j|)^α / max(|W_j|)^(1-α)`. Whenever the producer is a `LayerNormalization`, `1 / s_j` is folded straight into `gamma`/`beta` with zero extra runtime ops.
  3. **Mandatory `out_qdq` on TensorRT 11.5:** Micro-benchmarking revealed that leaving Q/DQ only on `MatMul` inputs triggers a **~9× slower** software-dequantize fallback (`2.35 ms/GEMM`, slowing `gmr_head` to `28.47 ms` — worse than FP16 Flash!). Adding calibrated output Q/DQ (`omax`) unlocks native Ampere **INT8 Tensor Core GEMMs** (`16.48 ms` GMR, `45.47 ms` GLR).
  4. **Selective FP16 protection (`--skip-gelu-fc2 --skip-o-proj`):** Post-GELU `fc2` and especially the 43 attention `o_proj` projections dominate INT8 error; keeping them in FP16 while quantizing QKV + FFN1 weights per-channel to symmetric INT8 cuts `gmr_head` expression error from `58–69%` down to `7.0–11.5%` PCA (`0.0038–0.0045` OpenXR 68-ch MAE, `cos 0.9994`) and `glr_head_large` error to `0.47–0.52 px`.

#### INT8 Quantization Ablation (`gmr_head` on RTX 3050 4 GB)

| Configuration | Quantized FCs | Engine Size | Latency (FPS) | Expr `rel_l2` / `cos` | Rot `rel_l2` | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Naive MinMax INT8 (`out_qdq`, no SmoothQuant) | `240 / 240` | 456 MB | 18.21 ms (54.9 FPS) | `58–69%` | degraded | Rejected (activation outlier collapse) |
| SmoothQuant `α=0.5`, **no `out_qdq`** (input Q/DQ only) | `240 / 240` | 459 MB | 28.47 ms (35.1 FPS) | `15.4–19.6%` (`0.984–0.988`) | `0.83–2.45%` | Rejected (slower than FP16 Flash; software fallback) |
| SmoothQuant `α=0.5` + `out_qdq`, skip `gelu_fc2` only (`o_proj` INT8) | `206 / 240` | 591 MB | 15.13 ms (66.1 FPS) | `36.4–46.7%` (`0.886–0.937`) | `16.9%` | Rejected (`o_proj` outliers corrupt pose & expr) |
| SmoothQuant `α=0.5` + `out_qdq`, skip `ratio>20×` (`o_proj` INT8) | `211 / 240` | 509 MB | 13.18 ms (75.9 FPS) | `31.7–43.7%` (`0.908–0.949`) | `4.0–7.2%` | Rejected (still high expression drift) |
| SmoothQuant `α=0.5` + `out_qdq`, skip `fc2` + `o_proj` + `ratio>25×` | `154 / 240` | 655 MB | 15.76 ms (63.5 FPS) | `9.6–12.3%` (`0.993–0.996`) | `1.04–1.76%` | Larger & slightly noisier than clean `fc2+o_proj` skip |
| **SmoothQuant `α=0.5` + `out_qdq`, skip `gelu_fc2` + `o_proj`** | **`163 / 240`** | **634 MB** | **16.48 ms (60.7 FPS)** | **`7.0–11.5%` (`0.993–0.998`) · OXR MAE `0.0038–0.0045`** | **`0.46–1.51%`** | **Selected (best speed/accuracy balance)** |

---

## Direct 383-PCA GNM Head vs. Stylized OpenXR Avatars

When driving stylized 68-channel avatars, the model's 383-dim PCA expression space is compressed through Google's `gnm-expression-mapper-v4` MLP into 68 semantic OpenXR channels. Selecting **GNM Head (383-PCA)** skips that compression entirely and evaluates Google's official `v4_0/gnm_head.npz` (17,821 vertices, 33,788 visible triangles after stripping the opaque outer cornea shell `eye_exteriors` so the real scleras, irises, and pupils show through):

![GNM Head 383-PCA Showcase across Neutral, Sample 01, and Sample 03](../docs/images/native_gnm_head_383pca.png)

- **Toggle `Use Tracked Identity`:** Blends `gmr_head`'s live 253-dim identity vector (`170` head/skin + `3` eye + `80` teeth) directly into the mesh and joint positions so the 3D head adapts to your actual facial proportions.
- **Exact screen-space mirroring:** Negating `X` and flipping triangle winding mirrors all 383 PCA components, asymmetric snarls, tongue bends, and head poses with zero approximation error.

---

## Setup, Build & Run

> **Storage Note:** All large models, ONNX files, and TensorRT engines are stored **outside the repo / OneDrive** under `%LOCALAPPDATA%\gnm-native-cache\` (or `~/.cache/gnm-native-cache/` on Linux).

### 1. Create the Native Environment (`native/.venv`)

Requires **Python 3.12** and an **NVIDIA GPU** (CUDA 13 / TensorRT 11.5 wheels are installed automatically via pip/uv):

```powershell
cd native
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e .
cd ..
```

### 2. Download Official Models & Assets

```powershell
# Shared runtime assets (OpenXR mapper + YuNet face detector)
native\.venv\Scripts\python.exe native\scripts\download_assets.py

# Full-size gmr_head (~1.79 GB) and/or glr_head_large (~1.51 GB)
native\.venv\Scripts\python.exe native\scripts\download_gmr.py
native\.venv\Scripts\python.exe native\scripts\download_glr_large.py
```

*(Optional — for **GNM Head (383-PCA)** mode, download `v4_0/gnm_head.npz` from `google/gnm-v4` into `%LOCALAPPDATA%\gnm-native-cache\gnm_head_model\v4_0\gnm_head.npz` via `huggingface_hub`.)*

### 3. Convert & Build Optimized TensorRT 11.5 Engines

#### `gmr_head` (Recommended Default — 60.7 FPS)
```powershell
# 1. TFLite -> FP32 ONNX (with 78 fused LayerNorms)
native\.venv\Scripts\python.exe native\scripts\convert_gmr_to_onnx.py

# 2. FP32 ONNX -> Mixed-Precision FP16 ONNX + FP16 TRT engine
native\.venv\Scripts\python.exe native\scripts\build_trt_gmr.py --fp16

# 3. Fuse 43/43 attention blocks to opset-23 FlashAttention + build FP16 Flash engine
native\.venv\Scripts\python.exe native\scripts\fuse_flash_attention.py `
  --in-onnx "$env:LOCALAPPDATA\gnm-native-cache\gmr_head\gmr_head_fp16.onnx" `
  --out-onnx "$env:LOCALAPPDATA\gnm-native-cache\gmr_head\gmr_head_fp16_flash.onnx" `
  --out-engine "$env:LOCALAPPDATA\gnm-native-cache\gmr_head\gmr_head_fp16_flash.engine"

# 4. GPU-calibrated SmoothQuant INT8 + FlashAttention engine (60.7 FPS, 634 MB)
native\.venv\Scripts\python.exe native\scripts\build_smoothquant_int8.py `
  --model gmr --calibrate --build --alpha 0.5 --skip-gelu-fc2 --skip-o-proj --tag sq_int8_flash
```

#### `glr_head_large` (729 Dense Landmarks + Tongue — 22.0 FPS)
```powershell
# 1. TFLite -> FP32/FP16 ONNX + FP16 TRT engine
native\.venv\Scripts\python.exe native\scripts\convert_and_build_glr_large.py

# 2. Fuse 33/35 attention blocks to opset-23 FlashAttention
native\.venv\Scripts\python.exe native\scripts\fuse_flash_attention.py `
  --in-onnx "$env:LOCALAPPDATA\gnm-native-cache\glr_head_large\glr_head_large_fp16.onnx" `
  --out-onnx "$env:LOCALAPPDATA\gnm-native-cache\glr_head_large\glr_head_large_fp16_flash.onnx" `
  --out-engine "$env:LOCALAPPDATA\gnm-native-cache\glr_head_large\glr_head_large_fp16_flash.engine"

# 3. GPU-calibrated SmoothQuant INT8 + FlashAttention engine (22.0 FPS, 540 MB)
native\.venv\Scripts\python.exe native\scripts\build_smoothquant_int8.py `
  --model glr --calibrate --build --alpha 0.5 --skip-gelu-fc2 --skip-o-proj --tag sq_int8_flash
```

### 4. Launch the Desktop App

```powershell
# Live webcam + best auto-discovered engine (prefers gmr_head_sq_int8_flash.engine)
native\.venv\Scripts\python.exe native\run_app.py

# Start directly with Google's 383-PCA GNM Head
native\.venv\Scripts\python.exe native\run_app.py --avatar gnm

# Run on sample video with Ribbit (avatar 2) or specific engine
native\.venv\Scripts\python.exe native\run_app.py --source video --avatar 2
native\.venv\Scripts\python.exe native\run_app.py --source webcam --avatar gnm --engine "$env:LOCALAPPDATA\gnm-native-cache\glr_head_large\glr_head_large_sq_int8_flash.engine"
```

### CLI Options (`native/run_app.py`)

| Flag | Values | Description |
| --- | --- | --- |
| `--source` | `webcam` \| `0` \| `video` \| `image1` \| `image3` \| `<path>` | Input source (default: `webcam`) |
| `--avatar` | `1..4` \| `gnm` \| `<path to .glb/.npz>` | Initial 3D avatar (default: `1` = Bloop) |
| `--engine` | `<path to .engine>` | Specific TensorRT engine (default: auto-discovers best Flash/INT8 engine) |
| `--smoke-test-sec` | `<float>` | Auto-exit after N seconds and print FPS/VRAM telemetry |

---

## Benchmarks & Verification Scripts

```powershell
# Benchmark engines (load time, VRAM, warm FPS, 20s soak FPS, accuracy vs. TFLite FP32)
native\.venv\Scripts\python.exe native\scripts\benchmark_gmr.py --engines fp16 fp16_flash sq_int8_flash

# End-to-end offline mapper + TRT + OpenGL render verification
native\.venv\Scripts\python.exe native\scripts\verify_pipeline.py --out-dir /tmp/gnm_verify
```
