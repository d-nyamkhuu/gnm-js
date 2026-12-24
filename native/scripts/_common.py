"""Shared cache-path, download, artefact-freshness, ONNX and TensorRT helpers for native scripts."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from collections.abc import Sequence
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
NATIVE_DIR = SCRIPT_DIR.parent
REPO_ROOT = NATIVE_DIR.parent
SAMPLES_DIR = REPO_ROOT / "public" / "samples"
VERIFY_IMAGES = (SAMPLES_DIR / "image_01.jpg", SAMPLES_DIR / "image_03.jpg")


def default_cache_root() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "gnm-native-cache"
    return Path.home() / ".cache" / "gnm-native-cache"


def check_cuda(res, ctx: str = "CUDA") -> None:
    from cuda.bindings import runtime as cudart

    err = res[0] if isinstance(res, tuple) else res
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"{ctx} failed with {err}")


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# --------------------------------------------------------------------------- downloads


def download_pinned(
    repo_id: str,
    repo_file: str,
    dest: Path,
    revision: str,
    sha256: str | None,
) -> Path:
    """
    Fetch one file at a fixed commit and check its SHA-256 before it replaces `dest`.

    A file that is already present is re-hashed, so a truncated or altered copy is downloaded
    again. Pass `sha256=None` only when the caller chose another revision on purpose.
    """
    if dest.exists() and sha256 is not None:
        if sha256_file(dest) == sha256:
            print(f"Already cached and verified: {dest}")
            return dest
        print(f"{dest} does not match the pinned SHA-256; downloading it again.")

    from huggingface_hub import hf_hub_download

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dest.parent / "_hf_download"
    print(f"Downloading {repo_id}@{revision[:12]}:{repo_file} -> {dest} ...")
    try:
        got = Path(
            hf_hub_download(
                repo_id=repo_id, filename=repo_file, repo_type="model", revision=revision, local_dir=str(tmp_dir)
            )
        )
        actual = sha256_file(got)
        if sha256 is not None and actual != sha256:
            raise RuntimeError(f"SHA-256 mismatch for {repo_id}:{repo_file}: expected {sha256}, got {actual}")
        shutil.move(str(got), dest)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"  Ready: {dest} ({dest.stat().st_size / (1024 * 1024):.2f} MB, sha256 {actual[:12]}...)")
    return dest


def run_model_download(name: str, pins) -> None:
    """Command line shared by the download_*.py model scripts."""
    import argparse

    parser = argparse.ArgumentParser(description=f"Download the pinned {name} TFLite model and metadata")
    parser.add_argument("--cache-dir", type=Path, default=default_cache_root() / name, help="Destination directory")
    parser.add_argument(
        "--revision", help="Use another upstream commit or tag. The pinned SHA-256 values are then not checked."
    )
    args = parser.parse_args()
    for pin in pins:
        download_pinned(
            pin.repo_id,
            pin.path,
            args.cache_dir / Path(pin.path).name,
            args.revision or pin.revision,
            None if args.revision else pin.sha256,
        )
    print(f"\nDone! {name} files are in: {args.cache_dir}")


# --------------------------------------------------------------------------- artefact freshness


def _with_external_data(path: Path) -> list[Path]:
    data = path.with_name(path.name + ".data")
    return [path, data] if data.exists() else [path]


def _fingerprint(sources: Sequence[Path], settings: dict | None) -> dict:
    files = [p for s in sources for p in _with_external_data(Path(s))]
    return {"sources": {p.name: sha256_file(p) for p in files}, "settings": settings or {}}


def _stamp_path(artefact: Path) -> Path:
    return artefact.with_name(artefact.name + ".stamp.json")


def is_fresh(artefact: Path, sources: Sequence[Path], settings: dict | None = None) -> bool:
    """True if `artefact` was completed from exactly these source files and settings."""
    stamp = _stamp_path(artefact)
    if not artefact.exists() or not stamp.exists():
        return False
    saved = json.loads(stamp.read_text(encoding="utf-8"))
    sizes = {p.name: p.stat().st_size for p in _with_external_data(artefact)}
    return saved["sizes"] == sizes and saved["inputs"] == _fingerprint(sources, settings)


def invalidate(artefact: Path) -> None:
    """Call before rebuilding, so that a build that fails halfway is never reused."""
    _stamp_path(artefact).unlink(missing_ok=True)


def mark_fresh(artefact: Path, sources: Sequence[Path], settings: dict | None = None) -> None:
    """Call once `artefact` is complete and has passed its checks."""
    sizes = {p.name: p.stat().st_size for p in _with_external_data(artefact)}
    payload = {"sizes": sizes, "inputs": _fingerprint(sources, settings)}
    _stamp_path(artefact).write_text(json.dumps(payload, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- ONNX and TensorRT


def save_onnx_external(model, onnx_path: Path) -> None:
    import onnx

    data_path = onnx_path.with_name(onnx_path.name + ".data")
    data_path.unlink(missing_ok=True)
    onnx.save_model(
        model,
        str(onnx_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=data_path.name,
        size_threshold=1024,
        convert_attribute=False,
    )
    print(
        f"  Saved {onnx_path.name} ({onnx_path.stat().st_size / 1e6:.2f} MB) + "
        f"{data_path.name} ({data_path.stat().st_size / 1e6:.2f} MB)"
    )


def serialize_trt_engine(onnx_path: Path, workspace_mb: int):
    """Compile an ONNX file into a serialized strongly-typed TensorRT engine."""
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(0)
    parser = trt.OnnxParser(net, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("TensorRT ONNX parse failed:\n" + "\n".join(errs))
    print(f"  Parsed {net.num_layers} layers | inputs={net.num_inputs} outputs={net.num_outputs}")

    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * 1024 * 1024)
    ser = builder.build_serialized_network(net, cfg)
    if ser is None:
        raise RuntimeError(f"TensorRT build failed for {onnx_path.name}")
    return ser


def build_trt_engine(onnx_path: Path, engine_path: Path, workspace_mb: int = 1280) -> None:
    print(f"\nBuilding TensorRT engine: {onnx_path.name} -> {engine_path.name} (workspace={workspace_mb} MiB)...")
    t0 = time.perf_counter()
    engine_path.write_bytes(serialize_trt_engine(onnx_path, workspace_mb))
    size_mb = engine_path.stat().st_size / (1024 * 1024)
    print(f"  Built {engine_path.name} in {time.perf_counter() - t0:.1f}s ({size_mb:.2f} MB)")
