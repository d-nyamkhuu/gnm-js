# GNM Tracker for Python & GNM-Native Avatar Studio (How-to Guide & CLI Reference)

Native **PySide6 + ModernGL (OpenGL 3.3 PBR) + NVIDIA TensorRT 11.5** desktop app that runs Google's full-size GNM v4.0 models (`gmr_head` and `glr_head_large`) locally on a **4 GB laptop GPU** (RTX 3050 Laptop or newer).

- **Want the architecture, TensorRT 11.5 Q/DQ findings, and SmoothQuant INT8 ablation benchmarks?** Read **[`docs/tensorrt-optimization.md`](https://github.com/d-nyamkhuu/gnm-tracker/blob/main/docs/tensorrt-optimization.md)**.
- **Want to install, convert models, and run the app right now?** Follow the steps below.

![GNM-Native Studio running GNM Head 383-PCA with gmr_head SmoothQuant INT8](https://raw.githubusercontent.com/d-nyamkhuu/gnm-tracker/main/docs/images/native_studio_gnm_head.png)

---

## Prerequisites

- **OS:** Windows 10/11 (PowerShell) or Linux
- **GPU:** NVIDIA Ampere or newer (tested on RTX 3050 Laptop 4 GB, CC 8.6) with a recent CUDA 13-compatible driver
- **Python:** 3.12 + [`uv`](https://docs.astral.sh/uv/)
- **Disk space:** about 15 GB for both models with every intermediate file, plus 3 GB for the Python environment. Models, ONNX weights and `.engine` files are stored outside the repository in `%LOCALAPPDATA%\gnm-native-cache\` on Windows or `~/.cache/gnm-native-cache/` on Linux so they stay out of Git and OneDrive. Afterwards the app only needs the `.engine` files and the assets from Step 2

---

## 1. Install the Native Environment

From the repository root:

```powershell
cd native
uv venv --python 3.12 .venv
# Install everything (headless SDK + PySide6/ModernGL desktop app + conversion scripts)
uv pip install --python .venv\Scripts\python.exe -e ".[all]"
# Or the headless SDK only, for a machine that already has the assets and .engine files:
# uv pip install --python .venv\Scripts\python.exe -e .
# The download and build scripts in Steps 2 and 3 also need the [build] extra:
# uv pip install --python .venv\Scripts\python.exe -e ".[build]"
cd ..
```

To use only the SDK in another project, install the released package with `pip install gnm-tracker`. It contains the Python code but no models or scripts, so you still need this repository for Steps 2 and 3, and the data files listed in Step 5 for `glr`.

The commands above install the `gnm_tracker` Python package in editable mode alongside `tensorrt-cu13` (`11.5.x`) and `cuda-python` (plus optional `[app]` GUI and `[build]` ONNX/TFLite conversion extras).

---

## 2. Download Models & Runtime Assets

Download the shared runtime assets (OpenXR expression mapper + YuNet face detector) and whichever tracking model(s) you want. Every file is pinned to a fixed revision and checked against its SHA-256:

```powershell
# Required: OpenXR mapper (2.7 MB) + YuNet face detector (227 KB; OpenCV 5 has no built-in fallback)
native\.venv\Scripts\python.exe native\scripts\download_assets.py

# Recommended default: gmr_head (~1.79 GB, direct 3D regression -> 60.7 FPS)
native\.venv\Scripts\python.exe native\scripts\download_gmr.py

# Optional: glr_head_large (~1.51 GB, 729 dense landmarks + 66-pt tongue -> 22.0 FPS)
native\.venv\Scripts\python.exe native\scripts\download_glr_large.py
```

### Optional: Enable Google's Direct 383-PCA GNM Head

To unlock **GNM Head (383-PCA)** (17,821-vertex parametric head with tracked 253-dim identity) in the Avatar dropdown, download `v4_0/gnm_head.npz` (~53.8 MB, Apache 2.0):

```powershell
native\.venv\Scripts\python.exe native\scripts\download_assets.py --gnm-head
```

---

## 3. Convert & Build TensorRT 11.5 Engines

Build the recommended **SmoothQuant INT8 + FlashAttention** engines once per machine (TensorRT engines are tied to your GPU architecture and TensorRT version).

Each step checks its result against the original TFLite model and exits with an error if the difference is above a limit. An engine that fails is kept as `<name>.engine.unverified`, which the app ignores. The engine builds accept `--limit NAME=VALUE` to change a limit, and every step accepts `--skip-verify`.

### `gmr_head` (about 60 FPS · 634 MB engine · 1.6 GB of GPU memory in use while the app runs)

```powershell
# 1. TFLite -> FP32 ONNX (with 78 fused LayerNorms)
native\.venv\Scripts\python.exe native\scripts\convert_gmr_to_onnx.py

# 2. FP32 ONNX -> Mixed-Precision FP16 ONNX + FP16 engine
native\.venv\Scripts\python.exe native\scripts\build_trt_gmr.py --mode fp16

# 3. Fuse 43/43 attention blocks to ONNX opset-23 FlashAttention
native\.venv\Scripts\python.exe native\scripts\fuse_flash_attention.py `
  --in-onnx "$env:LOCALAPPDATA\gnm-native-cache\gmr_head\gmr_head_fp16.onnx" `
  --out-onnx "$env:LOCALAPPDATA\gnm-native-cache\gmr_head\gmr_head_fp16_flash.onnx" `
  --out-engine "$env:LOCALAPPDATA\gnm-native-cache\gmr_head\gmr_head_fp16_flash.engine"

# 4. GPU-calibrate on the sample clip and build SmoothQuant INT8 + FlashAttention engine
native\.venv\Scripts\python.exe native\scripts\build_smoothquant_int8.py `
  --model gmr --calibrate --build --alpha 0.5 --skip-gelu-fc2 --skip-o-proj --tag sq_int8_flash
```

### `glr_head_large` (about 21 FPS · 540 MB engine · 1.55 GB of GPU memory in use while the app runs)

```powershell
# 1. TFLite -> FP32/FP16 ONNX + FP16 engine
native\.venv\Scripts\python.exe native\scripts\convert_and_build_glr_large.py

# 2. Fuse 33/35 attention blocks to ONNX opset-23 FlashAttention
native\.venv\Scripts\python.exe native\scripts\fuse_flash_attention.py `
  --in-onnx "$env:LOCALAPPDATA\gnm-native-cache\glr_head_large\glr_head_large_fp16.onnx" `
  --out-onnx "$env:LOCALAPPDATA\gnm-native-cache\glr_head_large\glr_head_large_fp16_flash.onnx" `
  --out-engine "$env:LOCALAPPDATA\gnm-native-cache\glr_head_large\glr_head_large_fp16_flash.engine"

# 3. GPU-calibrate on the sample clip and build SmoothQuant INT8 + FlashAttention engine
native\.venv\Scripts\python.exe native\scripts\build_smoothquant_int8.py `
  --model glr --calibrate --build --alpha 0.5 --skip-gelu-fc2 --skip-o-proj --tag sq_int8_flash
```

To calibrate on more faces than the sample clip has, add `--calib-media` with your own photos or videos. INT8 engines built before the held-out split used the two sample photos for calibration; rerun the last step to replace them. See [how accuracy is measured](https://github.com/d-nyamkhuu/gnm-tracker/blob/main/docs/tensorrt-optimization.md#rtx-3050-laptop-4-gb-benchmarks).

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

![GNM-Native Studio running glr_head_large 729-point tracker with Ribbit](https://raw.githubusercontent.com/d-nyamkhuu/gnm-tracker/main/docs/images/native_studio_glr_ribbit.png)

Inside the window you can hot-swap **Input Source**, **Avatar** (`Bloop`, `Ribbit`, `Mochi`, `Zorp`, `GNM Head (383-PCA)`, or any `.glb`), and **TensorRT Engine** live, adjust **Smoothing** and **Expr Gain**, click **Zero Pose** to re-center head/eye neutral, or toggle **Use Tracked Identity** when using `GNM Head` with `gmr_head`.

The avatar is drawn at your display's refresh rate, up to 120 Hz, however fast the tracker runs. If the webcam drops out, the app tries to reconnect five times over about 15 seconds, then shows a **Retry** button. The button also appears when an engine fails to load.

---

## 5. Use as a Headless Python SDK (`gnm_tracker`)

`gnm_tracker` mirrors the npm package's `gnm-tracker/core` with **zero PySide6 or OpenGL dependencies**, returning canonical 68-channel OpenXR weights, 383-dim PCA expressions, optional 253-dim identity, 3D head/eye pose, and (in `glr` mode) 729 dense landmarks:

```python
from gnm_tracker import GnmTrtTracker, OpenXRIdx

with GnmTrtTracker(mode="gmr") as tracker:
    # Accepts an image path, PIL.Image, or OpenCV HxWx3 ndarray. A path is treated as a photo.
    frame = tracker.predict("public/samples/image_03.jpg")
    if not frame.valid:
        raise SystemExit("No face found")
    jaw = frame.openxr_weights[OpenXRIdx.JAW_DROP]
    named = frame.openxr_dict()

    # Stream from webcam index (0) or video file path
    for f in tracker.stream("public/samples/clip_01.mp4", max_frames=30):
        print(f.infer_ms, f.head_rotvec)

    # Hot-swap live between gmr_head and glr_head_large (729 pts)
    tracker.set_mode("glr")
    glr_frame = tracker.predict("public/samples/image_03.jpg")
    print(glr_frame.landmarks_2d.shape)  # (729, 2)
```

- **No face:** `frame.valid` is `False`, and `landmarks_2d`, `bbox_xywh` and `identity_253` are `None`. Check it before using a frame.
- **Photos and streams:** a file path passed to `predict()` is treated as a photo, so nothing carries over from earlier images. Arrays and `PIL.Image` objects are treated as stream frames unless you pass `static_image=True`.
- **`glr` outside this repository:** it needs `gnm_v4_landmarks.json` and `gnm_v4_landmarks.bin` from `public/data/`. Copy both, then pass `gnm_data_dir=<folder>` or set the `GNM_DATA_DIR` environment variable. `gmr` does not need them.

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
| **`GNM Head (383-PCA)` missing from Avatar dropdown** | `v4_0/gnm_head.npz` is not cached locally. | Run `download_assets.py --gnm-head` from Step 2. |
| **Out-of-memory during engine build on 4 GB GPU** | Another GPU app (browser/game) is consuming VRAM during TRT compilation. | Close heavy GPU apps or pass a lower `--workspace-mb`, such as `768`. |
| **`accuracy check failed` during a build** | The converted model differs too much from the original. | Rebuild from the first step in Step 3, with the exact flags shown. Don't rename the `.unverified` file to use it. |
| **`No face detector available`** | The YuNet model is missing, and OpenCV 5 has no built-in fallback. | Run `download_assets.py` from Step 2. |
| **`GNM landmark basis not found`** | `glr` is running outside this repository without its data files. | Set `GNM_DATA_DIR` as described in Step 5. |

---

## CLI & Script Reference

### `native/run_app.py`

| Flag | Default | Allowed Values | Description |
| --- | --- | --- | --- |
| `--source` | `webcam` | `webcam`, `0`, `1`, `video`, `image1`, `image3`, `<path>` | Live camera index, bundled sample, or local video/image path |
| `--avatar` | `1` | `1`..`4`, `gnm`, `<path to .glb/.npz>` | Initial 3D avatar (`1`=Bloop, `2`=Ribbit, `3`=Mochi, `4`=Zorp, `gnm`=GNM Head 383-PCA) |
| `--engine` | Auto | `<path to .engine>` | Specific TensorRT engine (auto-discovery prioritizes `gmr` → `flash` → `sq_int8`) |
| `--smoke-test-sec` | `0.0` | `<float>` | Auto-exit after *N* seconds and print TRT FPS, OpenGL FPS, and VRAM summary |

### Verification, Benchmark & Test Scripts

| Script | Purpose | Example |
| --- | --- | --- |
| `native/scripts/benchmark_gmr.py` | Measure load time, GPU memory, warm FPS and 20 s sustained FPS. Add `--model glr` for `glr_head_large` | `native\.venv\Scripts\python.exe native\scripts\benchmark_gmr.py --engines fp16 fp16_flash sq_int8_flash` |
| `native/scripts/evaluate_accuracy.py` | Compare engines with the FP32 TFLite model on held-out images; exits with an error above the limits | `native\.venv\Scripts\python.exe native\scripts\evaluate_accuracy.py --model gmr --engine gmr_head_sq_int8_flash.engine` |
| `native/scripts/verify_pipeline.py` | Check the NumPy OpenXR mapper against `ai_edge_litert`, then the full pipeline on the samples, and save headless OpenGL renders | `native\.venv\Scripts\python.exe native\scripts\verify_pipeline.py --out-dir "$env:TEMP\gnm_verify"` |
| `native/tests/` | Unit tests. They need no GPU: TensorRT is replaced by a stand-in | `native\.venv\Scripts\python.exe -m unittest discover -s native/tests` |

---

## Further Reading

- **[TensorRT 11.5 Conversion, FlashAttention & SmoothQuant INT8 Deep-Dive](https://github.com/d-nyamkhuu/gnm-tracker/blob/main/docs/tensorrt-optimization.md)** — Architecture diagram, RTX 3050 benchmark progression, and the full INT8 quantization ablation study.
- **[Root README](https://github.com/d-nyamkhuu/gnm-tracker/blob/main/README.md)** — Web Studio, TypeScript SDK, and project overview.
