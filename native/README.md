# GNM-Native Avatar Studio (How-to Guide & CLI Reference)

Native **PySide6 + ModernGL (OpenGL 3.3 PBR) + NVIDIA TensorRT 11.5** desktop app that runs Google's full-size GNM v4.0 models (`gmr_head` and `glr_head_large`) locally on a **4 GB laptop GPU** (RTX 3050 Laptop or newer).

- **Want the architecture, TensorRT 11.5 Q/DQ findings, and SmoothQuant INT8 ablation benchmarks?** Read **[`docs/tensorrt-optimization.md`](../docs/tensorrt-optimization.md)**.
- **Want to install, convert models, and run the app right now?** Follow the steps below.

![GNM-Native Studio running GNM Head 383-PCA with gmr_head SmoothQuant INT8](../docs/images/native_studio_gnm_head.png)

---

## Prerequisites

- **OS:** Windows 10/11 (PowerShell) or Linux
- **GPU:** NVIDIA Ampere or newer (tested on RTX 3050 Laptop 4 GB, CC 8.6) with a recent CUDA 13-compatible driver
- **Python:** 3.12 + [`uv`](https://docs.astral.sh/uv/)
- **Disk space:** ~5–6 GB outside the repository (all large models, ONNX weights, and `.engine` files are stored in `%LOCALAPPDATA%\gnm-native-cache\` on Windows or `~/.cache/gnm-native-cache/` on Linux so they stay out of Git and OneDrive)

---

## 1. Install the Native Environment

From the repository root:

```powershell
cd native
uv venv --python 3.12 .venv
# Install everything (headless SDK + PySide6/ModernGL desktop app + conversion scripts)
uv pip install --python .venv\Scripts\python.exe -e ".[all]"
# Or headless Python SDK only (no PySide6 / ModernGL / ONNX required):
# uv pip install --python .venv\Scripts\python.exe -e .
cd ..
```

This installs the `gnm_native` Python package in editable mode alongside `tensorrt-cu13` (`11.5.x`) and `cuda-python` (plus optional `[app]` GUI and `[build]` ONNX/TFLite conversion extras).

---

## 2. Download Models & Runtime Assets

Download the shared runtime assets (OpenXR expression mapper + YuNet face detector) and whichever tracking model(s) you want:

```powershell
# Required: OpenXR mapper (2.6 MB) + YuNet face detector (227 KB)
native\.venv\Scripts\python.exe native\scripts\download_assets.py

# Recommended default: gmr_head (~1.79 GB, direct 3D regression -> 60.7 FPS)
native\.venv\Scripts\python.exe native\scripts\download_gmr.py

# Optional: glr_head_large (~1.51 GB, 729 dense landmarks + 66-pt tongue -> 22.0 FPS)
native\.venv\Scripts\python.exe native\scripts\download_glr_large.py
```

### Optional: Enable Google's Direct 383-PCA GNM Head

To unlock **GNM Head (383-PCA)** (17,821-vertex parametric head with tracked 253-dim identity) in the Avatar dropdown, download `v4_0/gnm_head.npz` (~53.8 MB, Apache 2.0):

```powershell
native\.venv\Scripts\python.exe -c "import os; from pathlib import Path; from huggingface_hub import hf_hub_download; d = Path(os.environ['LOCALAPPDATA']) / 'gnm-native-cache' / 'gnm_head_model'; d.mkdir(parents=True, exist_ok=True); print(hf_hub_download('google/gnm-v4', 'v4_0/gnm_head.npz', local_dir=str(d)))"
```

---

## 3. Convert & Build TensorRT 11.5 Engines

Build the recommended **SmoothQuant INT8 + FlashAttention** engines once per machine (TensorRT engines are tied to your GPU architecture and TensorRT version).

### `gmr_head` (60.7 FPS · 634 MB engine · 1.59 GB VRAM)

```powershell
# 1. TFLite -> FP32 ONNX (with 78 fused LayerNorms)
native\.venv\Scripts\python.exe native\scripts\convert_gmr_to_onnx.py

# 2. FP32 ONNX -> Mixed-Precision FP16 ONNX + FP16 engine
native\.venv\Scripts\python.exe native\scripts\build_trt_gmr.py --fp16

# 3. Fuse 43/43 attention blocks to ONNX opset-23 FlashAttention
native\.venv\Scripts\python.exe native\scripts\fuse_flash_attention.py `
  --in-onnx "$env:LOCALAPPDATA\gnm-native-cache\gmr_head\gmr_head_fp16.onnx" `
  --out-onnx "$env:LOCALAPPDATA\gnm-native-cache\gmr_head\gmr_head_fp16_flash.onnx" `
  --out-engine "$env:LOCALAPPDATA\gnm-native-cache\gmr_head\gmr_head_fp16_flash.engine"

# 4. GPU-calibrate (96 frames, ~3s) and build SmoothQuant INT8 + FlashAttention engine
native\.venv\Scripts\python.exe native\scripts\build_smoothquant_int8.py `
  --model gmr --calibrate --build --alpha 0.5 --skip-gelu-fc2 --skip-o-proj --tag sq_int8_flash
```

### `glr_head_large` (22.0 FPS · 540 MB engine · 1.55 GB VRAM)

```powershell
# 1. TFLite -> FP32/FP16 ONNX + FP16 engine
native\.venv\Scripts\python.exe native\scripts\convert_and_build_glr_large.py

# 2. Fuse 33/35 attention blocks to ONNX opset-23 FlashAttention
native\.venv\Scripts\python.exe native\scripts\fuse_flash_attention.py `
  --in-onnx "$env:LOCALAPPDATA\gnm-native-cache\glr_head_large\glr_head_large_fp16.onnx" `
  --out-onnx "$env:LOCALAPPDATA\gnm-native-cache\glr_head_large\glr_head_large_fp16_flash.onnx" `
  --out-engine "$env:LOCALAPPDATA\gnm-native-cache\glr_head_large\glr_head_large_fp16_flash.engine"

# 3. GPU-calibrate (96 frames, ~11s) and build SmoothQuant INT8 + FlashAttention engine
native\.venv\Scripts\python.exe native\scripts\build_smoothquant_int8.py `
  --model glr --calibrate --build --alpha 0.5 --skip-gelu-fc2 --skip-o-proj --tag sq_int8_flash
```

---

## 4. Launch the Desktop App

```powershell
# Default: live webcam + best auto-discovered engine (prefers gmr_head_sq_int8_flash)
native\.venv\Scripts\python.exe native\run_app.py

# Launch directly with Google's 383-PCA GNM Head
native\.venv\Scripts\python.exe native\run_app.py --avatar gnm

# Test on bundled sample video or photo without a webcam
native\.venv\Scripts\python.exe native\run_app.py --source video --avatar 2
native\.venv\Scripts\python.exe native\run_app.py --source image3 --avatar 2 --engine "$env:LOCALAPPDATA\gnm-native-cache\glr_head_large\glr_head_large_sq_int8_flash.engine"
```

![GNM-Native Studio running glr_head_large 729-point tracker with Ribbit](../docs/images/native_studio_glr_ribbit.png)

Inside the window you can hot-swap **Input Source**, **Avatar** (`Bloop`, `Ribbit`, `Mochi`, `Zorp`, `GNM Head (383-PCA)`, or any `.glb`), and **TensorRT Engine** live, adjust **Smoothing** and **Expr Gain**, click **Zero Pose** to re-center head/eye neutral, or toggle **Use Tracked Identity** when using `GNM Head` with `gmr_head`.

---

## 5. Use as a Headless Python SDK (`gnm_native`)

`gnm_native` mirrors `gnm-js/core` with **zero PySide6 or OpenGL dependencies**, returning canonical 68-channel OpenXR weights, 383-dim PCA expressions, optional 253-dim identity, 3D head/eye pose, and (in `glr` mode) 729 dense landmarks:

```python
from gnm_native import GnmTrtTracker, OpenXRIdx

with GnmTrtTracker(mode="gmr") as tracker:
    # Accepts an image path, PIL.Image, or OpenCV HxWx3 ndarray
    frame = tracker.predict("public/samples/image_03.jpg", static_image=True)
    jaw = frame.openxr_weights[OpenXRIdx.JAW_DROP]
    named = frame.openxr_dict()

    # Stream from webcam index (0) or video file path
    for f in tracker.stream("public/samples/clip_01.mp4", max_frames=30):
        print(f.infer_ms, f.head_rotvec)

    # Hot-swap live between gmr_head and glr_head_large (729 pts)
    tracker.set_mode("glr")
    glr_frame = tracker.predict("public/samples/image_03.jpg", static_image=True)
    print(glr_frame.landmarks_2d.shape)  # (729, 2)
```

Run the complete end-to-end example (including optional headless 3D vertex/normal evaluation via `GnmHeadMeshModel` + `GnmHeadMeshDriver`):

```powershell
native\.venv\Scripts\python.exe native\examples\headless_tracking.py
```

---

## Troubleshooting & Common Friction Points

| Symptom | Cause | Fix |
| --- | --- | --- |
| **Low `TRT Latency` (~18 ms) but `Tracker FPS` stays ~20 FPS on webcam** | DirectShow auto-exposure slows laptop webcam shutter to ~50 ms in dim lighting (confirmed by high `Cam Wait` in Telemetry). | Add brighter light facing you; check the negotiated format in the status bar (e.g., `Cam: 640x480 MJPG @30`). |
| **`No TensorRT .engine found` on launch** | Engines have not been built yet or live in a custom cache path. | Run Step 3 above, or pass `--engine <path-to-.engine>`. |
| **`GNM Head (383-PCA)` missing from Avatar dropdown** | `v4_0/gnm_head.npz` is not cached locally. | Run the optional `huggingface_hub` download command in Step 2. |
| **Out-of-memory during engine build on 4 GB GPU** | Another GPU app (browser/game) is consuming VRAM during TRT compilation. | Close heavy GPU apps or lower `--workspace-mb 1024`. |

---

## CLI & Script Reference

### `native/run_app.py`

| Flag | Default | Allowed Values | Description |
| --- | --- | --- | --- |
| `--source` | `webcam` | `webcam`, `0`, `1`, `video`, `image1`, `image3`, `<path>` | Live camera index, bundled sample, or local video/image path |
| `--avatar` | `1` | `1`..`4`, `gnm`, `<path to .glb/.npz>` | Initial 3D avatar (`1`=Bloop, `2`=Ribbit, `3`=Mochi, `4`=Zorp, `gnm`=GNM Head 383-PCA) |
| `--engine` | Auto | `<path to .engine>` | Specific TensorRT engine (auto-discovery prioritizes `gmr` → `flash` → `sq_int8`) |
| `--smoke-test-sec` | `0.0` | `<float>` | Auto-exit after *N* seconds and print TRT FPS, OpenGL FPS, and VRAM summary |

### Verification & Benchmark Scripts

| Script | Purpose | Example |
| --- | --- | --- |
| `native/scripts/benchmark_gmr.py` | Measure load time, VRAM, warm FPS, 20 s sustained FPS, and accuracy vs. `tflite_ref.npz` | `native\.venv\Scripts\python.exe native\scripts\benchmark_gmr.py --engines fp16 fp16_flash sq_int8_flash` |
| `native/scripts/verify_pipeline.py` | Verify NumPy OpenXR mapper vs. `ai_edge_litert` and save headless OpenGL renders | `native\.venv\Scripts\python.exe native\scripts\verify_pipeline.py --out-dir /tmp/gnm_verify` |

---

## Further Reading

- **[TensorRT 11.5 Conversion, FlashAttention & SmoothQuant INT8 Deep-Dive](../docs/tensorrt-optimization.md)** — Architecture diagram, RTX 3050 benchmark progression, and the full INT8 quantization ablation study.
- **[Root README](../README.md)** — Web Studio, TypeScript SDK, and project overview.
