"""Shared cache-path, ONNX external-data, CUDA check, and TensorRT build helpers for native scripts."""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import onnx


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


def save_onnx_external(model: onnx.ModelProto, onnx_path: Path) -> None:
    data_name = onnx_path.name + ".data"
    data_path = onnx_path.parent / data_name
    if data_path.exists():
        data_path.unlink()
    onnx.save_model(
        model,
        str(onnx_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=data_name,
        size_threshold=1024,
    )


def build_trt_engine(onnx_path: Path, engine_path: Path, workspace_mb: int = 1280) -> None:
    import tensorrt as trt

    print(f"Building TensorRT 11.5 engine -> {engine_path.name} (workspace={workspace_mb} MB)...")
    t0 = time.perf_counter()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(0)
    parser = trt.OnnxParser(net, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("TensorRT ONNX parse failed:\n" + "\n".join(errs))

    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * 1024 * 1024)
    ser = builder.build_serialized_network(net, cfg)
    if ser is None:
        raise RuntimeError(f"TensorRT build failed for {onnx_path.name}")
    engine_path.write_bytes(ser)
    print(f"  Built {engine_path.name} in {time.perf_counter() - t0:.1f}s ({engine_path.stat().st_size / (1024 * 1024):.2f} MB)")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
