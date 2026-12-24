# TensorRT 11.5 Conversion, FlashAttention & SmoothQuant INT8

This document explains **how and why** the native desktop app (`native/`) achieves real-time inference with Google's full-size GNM v4.0 models (~1.5–1.8 GB FP32 TFLite) inside a **4 GB laptop GPU** budget.

> Looking for installation and build commands? See the [Native Setup & CLI Guide](../native/README.md).

---

## System Architecture

![Native app components: the capture, tracker and Qt main threads, from webcam frame to rendered avatar](images/native_architecture.svg)

### Threading & Camera Capture Design
- **Strict CUDA thread affinity:** All TensorRT deserialization, `cudaMalloc`, `execute_async_v3`, hot-swapping, and teardown execute exclusively on the dedicated `TrackerWorker` `QThread` (`native/gnm_tracker/app/tracker_worker.py`).
- **Async `MJPG` webcam capture:** Live webcams negotiate `MJPG` fourcc before resolution/FPS and read frames on a background `_AsyncCameraReader` thread so DirectShow blocking waits overlap with TensorRT execution instead of idling the GPU.
- **Decoupled rendering:** The `QOpenGLWidget` viewport redraws at the display's refresh rate, up to 120 Hz, and interpolates poses and morph weights independently of tracker FPS so avatars stay smooth even if a webcam drops to 20–30 FPS in dim room light.

---

## How the Two Models Differ

Both models turn a photo of a face into the same kind of result: expression, head pose and gaze. They get there in different ways.

![The same photo through both models: gmr_head predicts 383 expression values in one step, while glr_head_large finds 729 points and then fits a 3D head that sets 152 values](images/model_comparison.svg)

- **`gmr_head` predicts the face directly.** One network pass gives every number, including the shape of the person's face. It never says where anything is in the image.
- **`glr_head_large` finds points first.** The network marks 729 points on the image, each with a confidence. A separate step on the CPU then moves a 3D head until it matches them, trusting confident points more.

| | `gmr_head` | `glr_head_large` |
| --- | --- | --- |
| **Input** | 252×252 | 448×448 (3.2× more pixels) |
| **Network speed (INT8)** | About 60 FPS | About 21 FPS, plus 4–5 ms per frame for the fit |
| **Points on the image** | None | 729, including 66 on the tongue |
| **Expression values set** | All 383 | 152 of 383; the rest stay at zero |
| **Face shape (identity)** | 253 values | Not returned; the fit estimates it internally |
| **Choose it for** | Live avatars, and the GNM head with your own face shape | Drawing or measuring points on the image, or seeing what the tracker saw |

Start with `gmr_head`: it is about three times faster, and the app and SDK pick it by default. This repository has no test of which model follows a real face more accurately. The error figures below only compare each engine with its own original model.

---

## Internal Neural Architecture (`gmr_head` vs. `glr_head_large`)

Both full-size models share a **24-layer ViT-Large encoder** (`14×14` patch embedder, `D = 1024`, `16` attention heads × `64`) and differ in spatial token resolution (`326` vs. `1,026` tokens) and query decoder design:

![Layers of gmr_head and glr_head_large: the same 24-block encoder with different decoders and outputs](images/gnm_model_architectures.svg)

---

## RTX 3050 Laptop (4 GB) Benchmarks

All isolated GPU numbers were measured warm (`100` runs after `20` warmup, including H2D + compute + D2H) on an **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM, Ampere CC 8.6)** via [`native/scripts/benchmark_gmr.py`](../native/scripts/benchmark_gmr.py) (add `--model glr` for `glr_head_large`).

How to read the tables:

- **Latency** is the originally recorded run. Repeat runs on the same laptop gave 25.5–26.1 / 19.7–20.2 / 16.0–17.8 ms for `gmr_head` and 99.5–99.9 / 60.7–61.0 / 47.2–47.3 ms for `glr_head_large`, so expect the INT8 engines to land between 56 and 62 FPS and near 21 FPS.
- **GPU memory** is what loading that engine added. The whole-device figure in brackets also counts about 790 MB that was in use before the engine was loaded, mostly by the CUDA runtime. The running app adds its OpenGL renderer: 1,592 MB (`gmr_head` INT8) and 1,550 MB (`glr_head_large` INT8) for the whole device.
- **Error** is measured by [`evaluate_accuracy.py`](../native/gnm_tracker/tools/evaluate_accuracy.py) against the FP32 TFLite model on 14 held-out images: 12 frames from the end of the sample clip and the two sample photos. None are used for calibration. This is a small set: the clip and one photo show the same person, so only the other photo shows an unseen face.
- **TFLite CPU** times are single calls without warmup, so treat them as orders of magnitude. No script in this repository reproduces them.

![FlashAttention + SmoothQuant INT8 cut latency 1.6-2.2x on RTX 3050 4 GB](images/rtx3050_tensorrt_benchmarks.png)

### `gmr_head` (252×252 · Direct 3D Pose, Identity & 383-PCA Expression)

| Stage | Latency | Warm FPS | Sustained FPS | Engine Size | GPU memory: engine (device) | OpenXR error: mean | Worst single channel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TFLite CPU (`ai_edge_litert` XNNPACK) | 2,264–5,350 ms | 0.2–0.4 FPS | — | 1,785.9 MB | — | Reference | Reference |
| TRT Mixed-Precision FP16 | 26.22 ms | 38.1 FPS | 38.7 FPS | 897.2 MB | 914 MB (1,701) | `0.0004` | `0.013` |
| TRT FP16 + FlashAttention | 19.49 ms | 51.3 FPS | 49.9 FPS | 896.4 MB | 912 MB (1,699) | `0.0003` | `0.008` |
| **TRT SmoothQuant INT8 + Flash** | **16.48 ms** | **60.7 FPS** | **61.6 FPS** | **633.9 MB** | **650 MB (1,439)** | **`0.0058`** | **`0.13`** |

OpenXR weights run from 0 to 1. The INT8 error is about 17 times the FP16 error: small on average, but a single channel can be off by 0.13, head rotation by up to 1.6° and gaze by up to 3.1° (the worst of two independent builds). Use an FP16 engine if that matters more than speed.

### `glr_head_large` (448×448 · 729 Dense Landmarks + 66-pt Tongue)

| Stage | Latency | Warm FPS | Engine Size | GPU memory: engine (device) | Landmark error: mean | p95 | Worst single point |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TFLite CPU (`ai_edge_litert` XNNPACK) | 9,652–11,264 ms | 0.09 FPS | 1,514.2 MB | — | Reference | Reference | Reference |
| TRT Mixed-Precision FP16 | 99.50 ms | 10.0 FPS | 759.2 MB | 856 MB (1,643) | `0.41 px` | `1.14 px` | `5.8 px` |
| TRT FP16 + FlashAttention | 58.97 ms | 17.0 FPS | 759.8 MB | 854 MB (1,641) | `0.42 px` | `1.14 px` | `5.0 px` |
| **TRT SmoothQuant INT8 + Flash** | **45.47 ms** | **22.0 FPS** | **539.8 MB** | **608 MB (1,405)** | **`0.53 px`** | **`1.34 px`** | **`6.7 px`** |

Landmark error is the straight-line (Euclidean) distance in the 448×448 crop. Earlier versions of this page gave `0.47–0.52 px` for INT8; that was the average error per axis, on the two photos only.

> **Engines built before the held-out split** were calibrated on frames that included both sample photos. They measure almost the same on the 14 images: for `gmr_head`, a mean OpenXR error of `0.0058`, worst channel `0.13`, and at most 1.9° of head and 3.4° of gaze error; for `glr_head_large`, `0.54 px`. Rerun Stage 4 to replace them.

---

## How the 4-Stage Conversion & Optimization Pipeline Works

Google distributes `gmr_head` and `glr_head_large` as **JAX-exported FP32 TFLite FlatBuffers** with decomposed LayerNorm and multi-head attention graphs. Optimizing them for TensorRT 11.5 required four stages:

![Four conversion steps from TFLite to TensorRT INT8, with size, latency and accuracy after each step](images/tensorrt_conversion_pipeline.svg)

### Stage 1: Zero-Copy `mmap` TFLite → FP32 ONNX with Fused `LayerNormalization`
- **Scripts:** [`convert_gmr_to_onnx.py`](../native/gnm_tracker/tools/convert_gmr_to_onnx.py), [`convert_and_build_glr_large.py`](../native/gnm_tracker/tools/convert_and_build_glr_large.py)
- Reads the >1.5 GB FlatBuffer via `mmap` (`TfliteMmapReader`) to avoid RAM spikes and emits external `.onnx.data` tensors.
- Pattern-matches decomposed TFLite LayerNorm subgraphs (`Mean → Sub → SquaredDifference → Mean → Add(eps) → Rsqrt → Mul → Mul(gamma) → Add(beta)`) into native ONNX `LayerNormalization` (**78** fused in `gmr_head`, **64** fused in `glr_head_large`).
- Both scripts compare the ONNX model with `ai_edge_litert` and exit with an error above a limit (`--max-err`, `--max-fp32-px`). Measured: `gmr_head` max error `9.15e-5`; `glr_head_large` mean landmark error `0.0002 px`, worst point `0.005 px`.

### Stage 2: Strongly-Typed Mixed-Precision FP16
- **Script:** [`build_trt_gmr.py`](../native/gnm_tracker/tools/build_trt_gmr.py)
- **TensorRT 11.5 is strictly strongly-typed:** legacy `BuilderFlag.FP16`, `BuilderFlag.INT8`, and `IInt8EntropyCalibrator2` are removed. Precision is defined solely by ONNX tensor dtypes and explicit `QuantizeLinear`/`DequantizeLinear` (Q/DQ) nodes.
- Converts the heavy ViT backbone and cross-attention decoder to **FP16**, while deliberately keeping the final regression heads (`fc_indices[-4:]` for GMR, `[-2:]` for GLR) and 6D-rotation / `unwarp` / `softplus` decode math in **FP32** so pose and landmarks keep full precision where it matters most.

### Stage 3: ONNX Opset-23 FlashAttention Fusion (`1.35×` to `1.69×` Faster)
- **Script:** [`fuse_flash_attention.py`](../native/gnm_tracker/tools/fuse_flash_attention.py)
- Matches both JAX→TFLite attention topologies:
  - **14-node pattern** (with 4D↔3D `Reshape` wrappers around BMMs) in `glr_head_large` → **33 / 35** fused.
  - **8-node pattern** (direct 4D BMMs) in `gmr_head` → **43 / 43** fused.
- Replaces each subgraph with one standard ONNX opset-23 `Attention` node (`scale=1.0`, `is_causal=0`, because `1/sqrt(d)` is already folded into the query projection).
- TensorRT 11.5 compiles opset-23 `Attention` directly into Ampere **FlashAttention (`_gemm_mha_v2`)** kernels — cutting `glr_head_large` from **99.5 → 59.0 ms** and `gmr_head` from **26.2 → 19.5 ms** with no measurable loss of accuracy. The script stops if fewer than 90% of the blocks match (`--min-fused`).

### Stage 4: GPU-Calibrated SmoothQuant INT8 (`+18%` to `+30%` Faster, `-29%` Smaller)
- **Script:** [`build_smoothquant_int8.py`](../native/gnm_tracker/tools/build_smoothquant_int8.py)

Four findings drove the final INT8 recipe:

1. **GPU-side per-channel calibration:** CPU ONNX Runtime calibration stalls on 1.7 GB ViTs. Instrumenting the FP16 FlashAttention graph with lightweight `Abs → ReduceMax` outputs runs 96 inputs (the first 60 frames of the sample clip, plus mirrored and brightness-shifted copies) on the RTX 3050 in **4–20 seconds**, immediately exposing severe channel outliers (up to **`80.1×`** max/median ratio on `gmr_head` and **`115×`** on `glr_head_large`).
2. **SmoothQuant (`α = 0.5`) with zero-overhead LayerNorm folding:** Migrates activation outlier difficulty into weights via `s_j = max(|X_j|)^α / max(|W_j|)^(1-α)`. When the producer is `LayerNormalization`, `1 / s_j` folds straight into `gamma`/`beta` with zero extra runtime ops.
3. **Mandatory `out_qdq` on TensorRT 11.5:** Micro-benchmarking proved that placing Q/DQ only on `MatMul` inputs triggers a **~9× slower** software-dequantize fallback (`2.35 ms/GEMM`, slowing `gmr_head` to `28.47 ms` — slower than FP16 Flash!). Adding calibrated output Q/DQ (`omax`) unlocks native Ampere **INT8 Tensor Core GEMMs** (`16.48 ms` GMR, `45.47 ms` GLR).
4. **Selective FP16 protection (`--skip-gelu-fc2 --skip-o-proj`):** Post-GELU `fc2` and especially the 43 attention `o_proj` projections dominate INT8 quantization error. Keeping those in FP16 while quantizing QKV + FFN1 weights per-channel to symmetric INT8 keeps the error within the limits above.

Every build script measures the finished engine on the held-out images and only saves it if it is within the limits in `evaluate_accuracy.py`. Otherwise it exits with an error and leaves the engine as `<name>.engine.unverified`.

#### `gmr_head` INT8 Quantization Ablation (RTX 3050 4 GB)

These are recorded values from the original study, measured on the two sample photos while they were still part of the calibration set. Use them to compare recipes, not as expected accuracy: on the 14 held-out images the selected recipe has a mean expression error of `14%` (worst image `28%`), and the `o_proj` INT8 recipe (row 3) `69%`. Only those two recipes have been rebuilt since.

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

![How a tracked face drives the GNM head with 383 values or an OpenXR avatar with 68 channels](images/rig_mapping_pipeline.svg)

Standard `.glb` avatars compress `gmr_head`'s 383-dim PCA expression vector through Google's `gnm-expression-mapper-v4` MLP into 68 semantic OpenXR channels. Selecting **GNM Head (383-PCA)** (`native/gnm_tracker/app/gnm_head_mesh.py`) bypasses that compression and evaluates Google's official `v4_0/gnm_head.npz` directly (17,821 vertices, 33,788 visible triangles after dropping the opaque outer cornea shell `eye_exteriors` so the real scleras, irises, and pupils render cleanly):

![The GNM head at rest, then following two sample photos, with and without the tracked face shape](images/native_gnm_head_383pca.png)

- **Tracked 253-dim Identity:** When enabled with `gmr_head`, blends the predicted head/skin (`170`), eye (`3`), and teeth (`80`) identity coefficients directly into the rest vertices and joint positions so the 3D head matches your facial proportions.
- **Exact Screen-Space Mirroring:** Negates `X` and flips triangle winding on the posed mesh, mirroring all 383 PCA components, asymmetric snarls, and tongue bends with zero approximation error.
- **Fast CPU Evaluation:** Transposed `(53463, 383)` BLAS matvec + `np.bincount` vertex normals run in **~8.35 ms** steady-state (~60–75 FPS live rendering alongside TensorRT).
