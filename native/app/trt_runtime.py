"""Shared TensorRT 11.5 strongly-typed CUDA runtime & cache-path utilities."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import tensorrt as trt
from cuda.bindings import runtime as cudart


def default_cache_root() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "gnm-native-cache"
    return Path.home() / ".cache" / "gnm-native-cache"


def default_mapper_path() -> Path:
    return default_cache_root() / "openxr_mapper" / "model.tflite"


def check_cuda(res, ctx: str) -> None:
    err = res[0] if isinstance(res, tuple) else res
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"{ctx} failed with {err}")


class TrtBaseRunner:
    """
    Reusable TensorRT 11.5 execution helper with strict CUDA thread affinity
    and leak-safe teardown if initialization fails partway through.
    """

    def __init__(self, engine_path: Path) -> None:
        self.engine_path = Path(engine_path)
        self._closed = False
        self._stream = None
        self._device_ptrs: list[int] = []
        self._inputs: dict[str, tuple[int, np.ndarray, tuple[int, ...], np.dtype]] = {}
        self._outputs: dict[str, tuple[int, np.ndarray, tuple[int, ...], np.dtype]] = {}
        self._context = None
        self._engine = None
        self._runtime = None

        if not self.engine_path.exists():
            raise FileNotFoundError(f"TensorRT engine not found: {self.engine_path}")

        try:
            check_cuda(cudart.cudaSetDevice(0), "cudaSetDevice")
            self._logger = trt.Logger(trt.Logger.WARNING)
            self._runtime = trt.Runtime(self._logger)
            self._engine = self._runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
            if self._engine is None:
                raise RuntimeError(f"Failed to deserialize TensorRT engine: {self.engine_path}")
            self._context = self._engine.create_execution_context()

            err, self._stream = cudart.cudaStreamCreate()
            check_cuda(err, "cudaStreamCreate")

            for i in range(self._engine.num_io_tensors):
                name = self._engine.get_tensor_name(i)
                shape = tuple(int(d) for d in self._engine.get_tensor_shape(name))
                dtype = np.dtype(trt.nptype(self._engine.get_tensor_dtype(name)))
                mode = self._engine.get_tensor_mode(name)
                host_buf = np.empty(shape, dtype=dtype)
                err, dev_ptr = cudart.cudaMalloc(host_buf.nbytes)
                check_cuda(err, f"cudaMalloc({name})")
                self._device_ptrs.append(dev_ptr)
                self._context.set_tensor_address(name, dev_ptr)
                if mode == trt.TensorIOMode.INPUT:
                    self._inputs[name] = (dev_ptr, host_buf, shape, dtype)
                else:
                    self._outputs[name] = (dev_ptr, host_buf, shape, dtype)
        except Exception:
            self.close()
            raise

    def execute(self, input_name: str, arr: np.ndarray) -> float:
        """Copy one input tensor H2D, run `execute_async_v3`, copy all outputs D2H, return ms."""
        if self._closed:
            raise RuntimeError(f"TrtBaseRunner ({self.engine_path.name}) is closed")

        t0 = time.perf_counter()
        dev_in, host_in, shape, dtype = self._inputs[input_name]
        if arr.dtype != dtype or tuple(arr.shape) != shape:
            host_in[...] = arr.astype(dtype).reshape(shape)
        else:
            np.copyto(host_in, arr)

        check_cuda(
            cudart.cudaMemcpyAsync(
                dev_in,
                host_in.ctypes.data,
                host_in.nbytes,
                cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                self._stream,
            ),
            "H2D",
        )
        if not self._context.execute_async_v3(self._stream):
            raise RuntimeError("execute_async_v3 failed")

        for name, (dev_out, host_out, _, _) in self._outputs.items():
            check_cuda(
                cudart.cudaMemcpyAsync(
                    host_out.ctypes.data,
                    dev_out,
                    host_out.nbytes,
                    cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                    self._stream,
                ),
                f"D2H({name})",
            )
        check_cuda(cudart.cudaStreamSynchronize(self._stream), "cudaStreamSynchronize")
        return (time.perf_counter() - t0) * 1000.0

    @staticmethod
    def vram_mb() -> tuple[float, float]:
        _, free_b, total_b = cudart.cudaMemGetInfo()
        return (total_b - free_b) / (1024.0 * 1024.0), total_b / (1024.0 * 1024.0)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for ptr in self._device_ptrs:
            cudart.cudaFree(ptr)
        self._device_ptrs.clear()
        if self._stream:
            cudart.cudaStreamDestroy(self._stream)
            self._stream = None
        self._context = None
        self._engine = None
        self._runtime = None
