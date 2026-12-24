# GNM Tracker: Python SDK & Desktop App (How-to Guide & CLI Reference)

Native **PySide6 + ModernGL (OpenGL 3.3 PBR) + NVIDIA TensorRT 11.5** desktop app that runs Google's full-size GNM v4.0 models (`gmr_head` and `glr_head_large`) locally on a **4 GB laptop GPU** (RTX 3050 Laptop or newer).

- **Want the architecture, TensorRT 11.5 Q/DQ findings, and SmoothQuant INT8 ablation benchmarks?** Read **[`docs/tensorrt-optimization.md`](https://github.com/d-nyamkhuu/gnm-tracker/blob/main/docs/tensorrt-optimization.md)**.
- **Want to install, convert models, and run the app right now?** Follow the steps below.

![GNM Tracker desktop app running GNM Head 383-PCA with gmr_head SmoothQuant INT8](https://raw.githubusercontent.com/d-nyamkhuu/gnm-tracker/main/docs/images/native_studio_gnm_head.png)

---

## Prerequisites

- **OS:** Windows 10/11 (PowerShell) or Linux
- **GPU:** NVIDIA Ampere or newer (tested on RTX 3050 Laptop 4 GB, CC 8.6) with a recent CUDA 13-compatible driver
- **Python:** 3.12 + [`uv`](https://docs.astral.sh/uv/)
- **Disk space:** about 6.5 GB for `gmr_head` (about 15 GB for both models if you also build every engine in Step 5), plus 3 GB for the Python environment. Models, ONNX weights and `.engine` files are stored outside the repository in `%LOCALAPPDATA%\gnm-native-cache\` on Windows or `~/.cache/gnm-native-cache/` on Linux so they stay out of Git and OneDrive. Afterwards the app only needs the `.engine` files and the small assets that setup downloads

---

## 1. Install

In your own project:

```powershell
uv add "gnm-tracker[all]"    # or: pip install "gnm-tracker[all]"
```

`[all]` includes the desktop app (`[app]`) and the tools that prepare the models (`[build]`). Plain `gnm-tracker` is the headless SDK only, for a machine that already has its engines.

Or from a clone of this repository, with the exact versions in `native/uv.lock`. Run every command below from the `native` folder:

```powershell
cd native
uv sync --all-extras
```

---

## 2. Set Up the Models

```powershell
uv run gnm-tracker setup
```

This downloads `gmr_head`, the recommended model, and builds a TensorRT engine for your GPU. Engines only work on the kind of GPU, operating system and TensorRT version they were built with, so run it once on each machine. On an RTX 3050 laptop it takes 3 to 4 minutes after the 1.9 GB download. If it is interrupted, run it again to continue.

| Option | What it does |
| --- | --- |
| `--model glr` or `--model all` | Set up `glr_head_large` (729 landmarks) instead, or both models |
| `--gnm-head` | Also download the **GNM Head (383-PCA)** avatar (17,821 vertices, 51 MB, Apache 2.0) |
| `--workspace-mb 768` | Use less GPU memory while building, if the build runs out |
| `--force` | Build the engine again, for example after a TensorRT update |

Every download is pinned to a fixed revision and checked against its SHA-256. The finished engine is compared with the original TFLite model on held-out images and only saved if it is within the limits.

---

## 3. Open the Desktop App

```powershell
# Webcam + best engine (prefers gmr_head_sq_int8_flash)
uv run gnm-tracker app

# Google's 383-PCA GNM Head (needs setup --gnm-head)
uv run gnm-tracker app --avatar gnm

# Santa: the same head as a realistic old man, or a cartoon version (both need setup --gnm-head)
uv run gnm-tracker app --avatar santa
uv run gnm-tracker app --avatar santa-cartoon

# Bundled sample video or photo, without a webcam
uv run gnm-tracker app --source video --avatar 2
```

![GNM Tracker desktop app running glr_head_large: Ribbit sticks its tongue out with the person in the sample video](https://raw.githubusercontent.com/d-nyamkhuu/gnm-tracker/main/docs/images/native_studio_glr_ribbit.png)

Inside the window you can hot-swap **Input Source**, **Avatar** (`Bloop`, `Ribbit`, `Mochi`, `Zorp`, `Santa (GNM Head)`, `Santa (Cartoon)`, `GNM Head (383-PCA)`, or any `.glb`), and **TensorRT Engine** live, adjust **Smoothing** and **Expr Gain**, click **Zero Pose** to re-center head/eye neutral, or toggle **Use Tracked Identity** when using `GNM Head` with `gmr_head`.

The avatar is drawn at your display's refresh rate, up to 120 Hz, however fast the tracker runs. If the webcam drops out, the app tries to reconnect five times over about 15 seconds, then shows a **Retry** button. The button also appears when an engine fails to load.

---

## 4. Use as a Headless Python SDK (`gnm_tracker`)

`gnm_tracker` mirrors the npm package's `gnm-tracker/core` with **zero PySide6 or OpenGL dependencies**, returning canonical 68-channel OpenXR weights, 383-dim PCA expressions, optional 253-dim identity, 3D head/eye pose, and (in `glr` mode) 729 dense landmarks:

```python
from gnm_tracker import GnmTrtTracker, OpenXRIdx

with GnmTrtTracker(mode="gmr") as tracker:
    # Accepts an image path, PIL.Image, or OpenCV HxWx3 ndarray. A path is treated as a photo.
    frame = tracker.predict("photo.jpg")
    if not frame.valid:
        raise SystemExit("No face found")
    jaw = frame.openxr_weights[OpenXRIdx.JAW_DROP]
    named = frame.openxr_dict()

    # Stream from webcam index (0) or video file path
    for f in tracker.stream("video.mp4", max_frames=30):
        print(f.infer_ms, f.head_rotvec)

    # Hot-swap live between gmr_head and glr_head_large (729 pts)
    tracker.set_mode("glr")
    glr_frame = tracker.predict("photo.jpg")
    print(glr_frame.landmarks_2d.shape)  # (729, 2)
```

- **No face:** `frame.valid` is `False`, and `landmarks_2d`, `bbox_xywh` and `identity_253` are `None`. Check it before using a frame.
- **Photos and streams:** a file path passed to `predict()` is treated as a photo, so nothing carries over from earlier images. Arrays and `PIL.Image` objects are treated as stream frames unless you pass `static_image=True`.

Run the complete end-to-end example (including optional headless 3D vertex/normal evaluation via `GnmHeadMeshModel` + `GnmHeadMeshDriver`):

```powershell
uv run examples/headless_tracking.py
```

---

## 5. Build Step by Step (Optional)

`gnm-tracker setup` runs these tools for you and only builds the final INT8 engine. Run them yourself to also get the FP16 engines, change the recipe or calibrate on your own footage. Add `--help` to any of them for its options. They need the `[build]` extra.

Each step checks its result against the original TFLite model and exits with an error if the difference is above a limit. An engine that fails is kept as `<name>.engine.unverified`, which the app ignores. The engine builds accept `--limit NAME=VALUE` to change a limit, and every step accepts `--skip-verify`.

```powershell
# OpenXR mapper + YuNet face detector, then the models
uv run python -m gnm_tracker.tools.download_assets
uv run python -m gnm_tracker.tools.download_gmr
uv run python -m gnm_tracker.tools.download_glr_large
```

### `gmr_head` (about 60 FPS · 634 MB engine · 1.6 GB of GPU memory in use while the app runs)

```powershell
# 1. TFLite -> FP32 ONNX (with 78 fused LayerNorms)
uv run python -m gnm_tracker.tools.convert_gmr_to_onnx

# 2. FP32 ONNX -> Mixed-Precision FP16 ONNX + FP16 engine
uv run python -m gnm_tracker.tools.build_trt_gmr --mode fp16

# 3. Fuse 43/43 attention blocks to ONNX opset-23 FlashAttention
uv run python -m gnm_tracker.tools.fuse_flash_attention `
  --in-onnx "$env:LOCALAPPDATA\gnm-native-cache\gmr_head\gmr_head_fp16.onnx" `
  --out-onnx "$env:LOCALAPPDATA\gnm-native-cache\gmr_head\gmr_head_fp16_flash.onnx" `
  --out-engine "$env:LOCALAPPDATA\gnm-native-cache\gmr_head\gmr_head_fp16_flash.engine"

# 4. GPU-calibrate on the sample clip and build SmoothQuant INT8 + FlashAttention engine
uv run python -m gnm_tracker.tools.build_smoothquant_int8 `
  --model gmr --calibrate --build --alpha 0.5 --skip-gelu-fc2 --skip-o-proj --tag sq_int8_flash
```

### `glr_head_large` (about 21 FPS · 540 MB engine · 1.55 GB of GPU memory in use while the app runs)

```powershell
# 1. TFLite -> FP32/FP16 ONNX + FP16 engine
uv run python -m gnm_tracker.tools.convert_and_build_glr_large

# 2. Fuse 33/35 attention blocks to ONNX opset-23 FlashAttention
uv run python -m gnm_tracker.tools.fuse_flash_attention `
  --in-onnx "$env:LOCALAPPDATA\gnm-native-cache\glr_head_large\glr_head_large_fp16.onnx" `
  --out-onnx "$env:LOCALAPPDATA\gnm-native-cache\glr_head_large\glr_head_large_fp16_flash.onnx" `
  --out-engine "$env:LOCALAPPDATA\gnm-native-cache\glr_head_large\glr_head_large_fp16_flash.engine"

# 3. GPU-calibrate on the sample clip and build SmoothQuant INT8 + FlashAttention engine
uv run python -m gnm_tracker.tools.build_smoothquant_int8 `
  --model glr --calibrate --build --alpha 0.5 --skip-gelu-fc2 --skip-o-proj --tag sq_int8_flash
```

To calibrate on more faces than the sample clip has, add `--calib-media` with your own photos or videos. INT8 engines built before the held-out split used the two sample photos for calibration; rerun the last step to replace them. See [how accuracy is measured](https://github.com/d-nyamkhuu/gnm-tracker/blob/main/docs/tensorrt-optimization.md#rtx-3050-laptop-4-gb-benchmarks).

---

## Troubleshooting & Common Friction Points

| Symptom | Cause | Fix |
| --- | --- | --- |
| **Low `TRT Latency` (~18 ms) but `Tracker FPS` stays ~20 FPS on webcam** | DirectShow auto-exposure slows laptop webcam shutter to ~50 ms in dim lighting (confirmed by high `Cam Wait` in Telemetry). | Add brighter light facing you; check the negotiated format in the status bar (e.g., `Cam: 640x480 MJPG @30`). |
| **`No TensorRT .engine found` on launch** | Engines have not been built yet or live in a custom cache path. | Run `gnm-tracker setup`, or pass `--engine <path-to-.engine>`. |
| **`GNM Head (383-PCA)` or `Santa` missing from Avatar dropdown** | `v4_0/gnm_head.npz` is not cached locally. | Run `gnm-tracker setup --gnm-head`. |
| **Out-of-memory during engine build on 4 GB GPU** | Another GPU app (browser/game) is consuming VRAM during TRT compilation. | Close heavy GPU apps or run `gnm-tracker setup --workspace-mb 768`. |
| **`accuracy check failed` during a build** | The converted model differs too much from the original. | Run `gnm-tracker setup --force`. Don't rename the `.unverified` file to use it. |
| **`No face detector available`** | The YuNet model is missing, and OpenCV 5 has no built-in fallback. | Run `gnm-tracker setup`. |

---

## CLI & Script Reference

### `gnm-tracker app`

| Flag | Default | Allowed Values | Description |
| --- | --- | --- | --- |
| `--source` | `webcam` | `webcam`, `0`, `1`, `video`, `image1`, `image3`, `<path>` | Live camera index, bundled sample, or local video/image path |
| `--avatar` | `1` | `1`..`4`, `santa`, `santa-cartoon`, `gnm`, `<path to .glb/.npz>` | Initial 3D avatar (`1`=Bloop, `2`=Ribbit, `3`=Mochi, `4`=Zorp, `santa`=GNM Head dressed as Santa, `santa-cartoon`=cartoon Santa on the GNM Head, `gnm`=GNM Head 383-PCA) |
| `--engine` | Auto | `<path to .engine>` | Specific TensorRT engine (auto-discovery prioritizes `gmr` → `flash` → `sq_int8`) |
| `--smoke-test-sec` | `0.0` | `<float>` | Auto-exit after *N* seconds and print TRT FPS, OpenGL FPS, and VRAM summary |

### Verification, Benchmark & Test Scripts

| Script | Purpose | Example |
| --- | --- | --- |
| `native/scripts/benchmark_gmr.py` | Measure load time, GPU memory, warm FPS and 20 s sustained FPS. Add `--model glr` for `glr_head_large` | `uv run scripts/benchmark_gmr.py --engines fp16 fp16_flash sq_int8_flash` |
| `gnm_tracker.tools.evaluate_accuracy` | Compare engines with the FP32 TFLite model on held-out images; exits with an error above the limits | `uv run python -m gnm_tracker.tools.evaluate_accuracy --model gmr --engine gmr_head_sq_int8_flash.engine` |
| `native/scripts/verify_pipeline.py` | Check the NumPy OpenXR mapper against `ai_edge_litert`, then the full pipeline on the samples, and save headless OpenGL renders | `uv run scripts/verify_pipeline.py --out-dir "$env:TEMP\gnm_verify"` |
| `native/tests/` | Unit tests. They need no GPU: TensorRT is replaced by a stand-in | `uv run python -m unittest discover -s tests` |

---

## Further Reading

- **[TensorRT 11.5 Conversion, FlashAttention & SmoothQuant INT8 Deep-Dive](https://github.com/d-nyamkhuu/gnm-tracker/blob/main/docs/tensorrt-optimization.md)** — Architecture diagram, RTX 3050 benchmark progression, and the full INT8 quantization ablation study.
- **[Root README](https://github.com/d-nyamkhuu/gnm-tracker/blob/main/README.md)** — Web Studio, TypeScript SDK, and project overview.

---

## License

The code is MIT. The bundled GNM landmark data and sample media, and the models that `gnm-tracker setup` downloads from Google, come from [google/GNM](https://github.com/google/GNM) (Apache 2.0).
