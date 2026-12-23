# TensorRT 11.5 Conversion, FlashAttention & SmoothQuant INT8

This document explains **how and why** the native desktop app (`native/`) achieves real-time inference with Google's full-size GNM v4.0 models (~1.5–1.8 GB FP32 TFLite) inside a **4 GB laptop GPU** budget.

> Looking for installation and build commands? See the [Native Setup & CLI Guide](../native/README.md).

---

## System Architecture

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

### Threading & Camera Capture Design
- **Strict CUDA thread affinity:** All TensorRT deserialization, `cudaMalloc`, `execute_async_v3`, hot-swapping, and teardown execute exclusively on the dedicated `TrackerWorker` `QThread` (`native/app/tracker_worker.py`).
- **Async `MJPG` webcam capture:** Live webcams negotiate `MJPG` fourcc before resolution/FPS and read frames on a background `_AsyncCameraReader` thread so DirectShow blocking waits overlap with TensorRT execution instead of idling the GPU.
- **Decoupled 60–90 Hz rendering:** The `QOpenGLWidget` viewport interpolates poses and morph weights independently of tracker FPS so avatars stay smooth even if a webcam drops to 20–30 FPS in dim room light.

---

## RTX 3050 Laptop (4 GB) Benchmarks

All isolated GPU numbers were measured warm (`100` runs after `20` warmup, including H2D + compute + D2H) on an **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM, Ampere CC 8.6)** via [`native/scripts/benchmark_gmr.py`](../native/scripts/benchmark_gmr.py) and checked against `ai_edge_litert` FP32 TFLite outputs.

![FlashAttention + SmoothQuant INT8 cut latency 1.6-2.2x on RTX 3050 4 GB](images/rtx3050_tensorrt_benchmarks.png)

### `gmr_head` (252×252 · Direct 3D Pose, Identity & 383-PCA Expression)

| Stage | Latency | Warm FPS | Soak FPS | Engine Size | GPU VRAM | Accuracy vs. TFLite FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| TFLite CPU (`ai_edge_litert` XNNPACK) | 2,264–5,350 ms | 0.2–0.4 FPS | — | 1,785.9 MB | — | Reference |
| TRT Mixed-Precision FP16 | 26.22 ms | 38.1 FPS | 38.0 FPS | 897.2 MB | 1,701 MB | Cosine `0.99996–1.00000` |
| TRT FP16 + FlashAttention | 19.49 ms | 51.3 FPS | 49.9 FPS | 896.4 MB | 1,699 MB | Cosine `0.99995–1.00000` |
| **TRT SmoothQuant INT8 + Flash** | **16.48 ms** | **60.7 FPS** | **61.6 FPS** | **633.9 MB** | **1,592 MB** | **OpenXR 68-ch MAE `0.0038–0.0045`, cos `0.9991–0.9996`** |

### `glr_head_large` (448×448 · 729 Dense Landmarks + 66-pt Tongue)

| Stage | Latency | Warm FPS | Engine Size | GPU VRAM | Accuracy vs. TFLite FP32 |
| --- | ---: | ---: | ---: | ---: | --- |
| TFLite CPU (`ai_edge_litert` XNNPACK) | 9,652–11,264 ms | 0.09 FPS | 1,514.2 MB | — | Reference |
| TRT Mixed-Precision FP16 | 99.50 ms | 10.0 FPS | 759.2 MB | 1,643 MB | Mean `0.40 px` (448×448) |
| TRT FP16 + FlashAttention | 58.97 ms | 17.0 FPS | 759.8 MB | 1,641 MB | Mean `0.39–0.41 px` |
| **TRT SmoothQuant INT8 + Flash** | **45.47 ms** | **22.0 FPS** | **539.8 MB** | **1,550 MB** | **Mean `0.47–0.52 px` (p95 `1.51 px`)** |

---

## How the 4-Stage Conversion & Optimization Pipeline Works

Google distributes `gmr_head` and `glr_head_large` as **JAX-exported FP32 TFLite FlatBuffers** with decomposed LayerNorm and multi-head attention graphs. Optimizing them for TensorRT 11.5 required four stages:

### Stage 1: Zero-Copy `mmap` TFLite → FP32 ONNX with Fused `LayerNormalization`
- **Scripts:** [`convert_gmr_to_onnx.py`](../native/scripts/convert_gmr_to_onnx.py), [`convert_and_build_glr_large.py`](../native/scripts/convert_and_build_glr_large.py)
- Reads the >1.5 GB FlatBuffer via `mmap` (`TfliteMmapReader`) to avoid RAM spikes and emits external `.onnx.data` tensors.
- Pattern-matches decomposed TFLite LayerNorm subgraphs (`Mean → Sub → SquaredDifference → Mean → Add(eps) → Rsqrt → Mul → Mul(gamma) → Add(beta)`) into native ONNX `LayerNormalization` (**78** fused in `gmr_head`, **64** fused in `glr_head_large`).
- Verified numerical parity against `ai_edge_litert`: `gmr_head` max error `9.15e-5`; `glr_head_large` mean coordinate error `0.00013–0.00015 px`.

### Stage 2: Strongly-Typed Mixed-Precision FP16
- **Script:** [`build_trt_gmr.py`](../native/scripts/build_trt_gmr.py)
- **TensorRT 11.5 is strictly strongly-typed:** legacy `BuilderFlag.FP16`, `BuilderFlag.INT8`, and `IInt8EntropyCalibrator2` are removed. Precision is defined solely by ONNX tensor dtypes and explicit `QuantizeLinear`/`DequantizeLinear` (Q/DQ) nodes.
- Converts the heavy ViT backbone and cross-attention decoder to **FP16**, while deliberately keeping the final regression heads (`fc_indices[-4:]` for GMR, `[-2:]` for GLR) and 6D-rotation / `unwarp` / `softplus` decode math in **FP32** so pose and landmarks stay jitter-free.

### Stage 3: ONNX Opset-23 FlashAttention Fusion (`1.35×` to `1.69×` Faster)
- **Script:** [`fuse_flash_attention.py`](../native/scripts/fuse_flash_attention.py)
- Matches both JAX→TFLite attention topologies:
  - **14-node pattern** (with 4D↔3D `Reshape` wrappers around BMMs) in `glr_head_large` → **33 / 35** fused.
  - **8-node pattern** (direct 4D BMMs) in `gmr_head` → **43 / 43** fused.
- Replaces each subgraph with one standard ONNX opset-23 `Attention` node (`scale=1.0`, `is_causal=0`, because `1/sqrt(d)` is already folded into the query projection).
- TensorRT 11.5 compiles opset-23 `Attention` directly into Ampere **FlashAttention (`_gemm_mha_v2`)** kernels — cutting `glr_head_large` from **99.5 → 59.0 ms** and `gmr_head` from **26.2 → 19.5 ms** at identical accuracy.

### Stage 4: GPU-Calibrated SmoothQuant INT8 (`+19%` to `+30%` Faster, `-29%` Smaller)
- **Script:** [`build_smoothquant_int8.py`](../native/scripts/build_smoothquant_int8.py)

Four findings drove the final INT8 recipe:

1. **GPU-side per-channel calibration:** CPU ONNX Runtime calibration stalls on 1.7 GB ViTs. Instrumenting the FP16 FlashAttention graph with lightweight `Abs → ReduceMax` outputs runs 96 real face frames on the RTX 3050 in **3–11 seconds**, immediately exposing severe channel outliers (up to **`80.1×`** max/median ratio on `gmr_head` and **`115×`** on `glr_head_large`).
2. **SmoothQuant (`α = 0.5`) with zero-overhead LayerNorm folding:** Migrates activation outlier difficulty into weights via `s_j = max(|X_j|)^α / max(|W_j|)^(1-α)`. When the producer is `LayerNormalization`, `1 / s_j` folds straight into `gamma`/`beta` with zero extra runtime ops.
3. **Mandatory `out_qdq` on TensorRT 11.5:** Micro-benchmarking proved that placing Q/DQ only on `MatMul` inputs triggers a **~9× slower** software-dequantize fallback (`2.35 ms/GEMM`, slowing `gmr_head` to `28.47 ms` — slower than FP16 Flash!). Adding calibrated output Q/DQ (`omax`) unlocks native Ampere **INT8 Tensor Core GEMMs** (`16.48 ms` GMR, `45.47 ms` GLR).
4. **Selective FP16 protection (`--skip-gelu-fc2 --skip-o-proj`):** Post-GELU `fc2` and especially the 43 attention `o_proj` projections dominate INT8 quantization error. Keeping those in FP16 while quantizing QKV + FFN1 weights per-channel to symmetric INT8 preserves near-lossless tracking.

#### `gmr_head` INT8 Quantization Ablation (RTX 3050 4 GB)

| Configuration | Quantized FCs | Engine Size | Latency (FPS) | Expr `rel_l2` / `cos` | Rot `rel_l2` | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Naive MinMax INT8 (`out_qdq`, no SmoothQuant) | `240 / 240` | 456 MB | 18.21 ms (54.9 FPS) | `58–69%` | degraded | Rejected (activation outlier collapse) |
| SmoothQuant `α=0.5`, **no `out_qdq`** (input Q/DQ only) | `240 / 240` | 459 MB | 28.47 ms (35.1 FPS) | `15.4–19.6%` (`0.984–0.988`) | `0.83–2.45%` | Rejected (slower than FP16 Flash; software fallback) |
| SmoothQuant `α=0.5` + `out_qdq`, skip `gelu_fc2` only (`o_proj` INT8) | `206 / 240` | 591 MB | 15.13 ms (66.1 FPS) | `36.4–46.7%` (`0.886–0.937`) | `16.9%` | Rejected (`o_proj` outliers corrupt pose & expr) |
| SmoothQuant `α=0.5` + `out_qdq`, skip `ratio>20×` (`o_proj` INT8) | `211 / 240` | 509 MB | 13.18 ms (75.9 FPS) | `31.7–43.7%` (`0.908–0.949`) | `4.0–7.2%` | Rejected (still high expression drift) |
| SmoothQuant `α=0.5` + `out_qdq`, skip `fc2` + `o_proj` + `ratio>25×` | `154 / 240` | 655 MB | 15.76 ms (63.5 FPS) | `9.6–12.3%` (`0.993–0.996`) | `1.04–1.76%` | Larger & noisier than clean `fc2+o_proj` skip |
| **SmoothQuant `α=0.5` + `out_qdq`, skip `gelu_fc2` + `o_proj`** | **`163 / 240`** | **634 MB** | **16.48 ms (60.7 FPS)** | **`7.0–11.5%` (`0.993–0.998`) · OXR MAE `0.0038–0.0045`** | **`0.46–1.51%`** | **Selected (best speed/accuracy balance)** |

---

## Direct 383-PCA GNM Head vs. 68-Channel OpenXR Avatars

Standard `.glb` avatars compress `gmr_head`'s 383-dim PCA expression vector through Google's `gnm-expression-mapper-v4` MLP into 68 semantic OpenXR channels. Selecting **GNM Head (383-PCA)** (`native/app/gnm_head_mesh.py`) bypasses that compression and evaluates Google's official `v4_0/gnm_head.npz` directly (17,821 vertices, 33,788 visible triangles after dropping the opaque outer cornea shell `eye_exteriors` so the real scleras, irises, and pupils render cleanly):

![GNM Head 383-PCA Showcase across Neutral, Sample 01, and Sample 03](images/native_gnm_head_383pca.png)

- **Tracked 253-dim Identity:** When enabled with `gmr_head`, blends the predicted head/skin (`170`), eye (`3`), and teeth (`80`) identity coefficients directly into the rest vertices and joint positions so the 3D head matches your facial proportions.
- **Exact Screen-Space Mirroring:** Negates `X` and flips triangle winding on the posed mesh, mirroring all 383 PCA components, asymmetric snarls, and tongue bends with zero approximation error.
- **Fast CPU Evaluation:** Transposed `(53463, 383)` BLAS matvec + `np.bincount` vertex normals run in **~8.35 ms** steady-state (~60–75 FPS live rendering alongside TensorRT).
