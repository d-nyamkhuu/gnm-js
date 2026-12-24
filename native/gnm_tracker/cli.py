"""The `gnm-tracker` command: `setup` prepares the models, `app` opens the desktop app."""

from __future__ import annotations

import argparse
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

from .app import launch
from .app.paths import default_cache_root
from .tools._common import is_fresh

ENGINE_TAG = "sq_int8_flash"
MODELS = {"gmr": "gmr_head", "glr": "glr_head_large"}


def require(extra: str, *modules: str) -> None:
    missing = [m for m in modules if find_spec(m) is None]
    if missing:
        raise SystemExit(f'Missing {", ".join(missing)}. Install them with: pip install "gnm-tracker[{extra}]"')


def require_gpu() -> None:
    from cuda.bindings import runtime as cudart

    try:
        err, count = cudart.cudaGetDeviceCount()
    except RuntimeError as exc:  # the CUDA library itself could not be loaded
        raise SystemExit(f"No usable NVIDIA driver found: {exc}") from exc
    if err != cudart.cudaError_t.cudaSuccess or count < 1:
        raise SystemExit("No NVIDIA GPU found. Setup needs one, because engines are built for the GPU they run on.")


def run_tool(name: str, *args: str | Path) -> None:
    """Each step gets its own process, so its GPU memory and RAM are free again for the next one."""
    print(f"\n=== {name}", flush=True)
    code = subprocess.run([sys.executable, "-P", "-m", f"gnm_tracker.tools.{name}", *map(str, args)]).returncode
    if code:
        raise SystemExit(f"\nSetup stopped: {name} failed (exit code {code}). Run the same command again to resume.")


def build_model(model: str, force: bool, workspace_mb: int | None) -> None:
    name = MODELS[model]
    folder = default_cache_root() / name
    engine = folder / f"{name}_{ENGINE_TAG}.engine"
    if engine.exists() and not force:
        print(f"\n{engine.name} is already built. Use --force to build it again.")
        return

    fp16, flash = folder / f"{name}_fp16.onnx", folder / f"{name}_fp16_flash.onnx"
    if model == "gmr":
        run_tool("download_gmr", "--cache-dir", folder)
        if not is_fresh(folder / f"{name}_fp32.onnx", [folder / "model.tflite"]):
            run_tool("convert_gmr_to_onnx", "--cache-dir", folder)
        run_tool("build_trt_gmr", "--cache-dir", folder, "--mode", "fp16", "--onnx-only", "--skip-onnx-gen")
    else:
        run_tool("download_glr_large", "--cache-dir", folder)
        run_tool("convert_and_build_glr_large", "--cache-dir", folder, "--onnx-only")
    run_tool("fuse_flash_attention", "--in-onnx", fp16, "--out-onnx", flash)
    # The recipe chosen in docs/tensorrt-optimization.md. This step also checks the finished engine.
    recipe = ["--alpha", "0.5", "--skip-gelu-fc2", "--skip-o-proj", "--tag", ENGINE_TAG]
    if workspace_mb:
        recipe += ["--workspace-mb", str(workspace_mb)]
    run_tool("build_smoothquant_int8", "--model", model, "--cache-dir", folder, "--build", *recipe)


def setup(args: argparse.Namespace) -> int:
    require("build", "onnx", "onnxruntime", "huggingface_hub", "ai_edge_litert")
    require_gpu()
    run_tool("download_assets", *(["--gnm-head"] if args.gnm_head else []))
    for model in MODELS if args.model == "all" else [args.model]:
        build_model(model, args.force, args.workspace_mb)
    print(f"\nReady. Models and engines are in {default_cache_root()}")
    return 0


def app(args: argparse.Namespace) -> int:
    require("app", "PySide6", "moderngl")
    return launch.run(args)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gnm-tracker", description="Real-time face tracking on NVIDIA GPUs")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("setup", help="Download a model and build its TensorRT engine for this GPU")
    p.add_argument("--model", choices=[*MODELS, "all"], default="gmr", help="gmr (default) | glr | all")
    p.add_argument("--gnm-head", action="store_true", help="Also download the GNM Head avatar (51 MB)")
    p.add_argument("--workspace-mb", type=int, help="GPU memory for building; lower it if the build runs out")
    p.add_argument("--force", action="store_true", help="Build again even if the engine exists")
    p.set_defaults(run=setup)

    p = commands.add_parser("app", help="Open the desktop app")
    launch.add_arguments(p)
    p.set_defaults(run=app)

    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
