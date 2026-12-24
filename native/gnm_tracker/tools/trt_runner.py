"""Minimal TensorRT runner that also reports load time and GPU memory."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import tensorrt as trt
from cuda.bindings import runtime as cudart

from ._common import check_cuda

MIB = 1024 * 1024


def device_memory_mb() -> tuple[float, float]:
    """(used, total) MiB of the whole GPU, including every other process and the driver."""
    res = cudart.cudaMemGetInfo()
    check_cuda(res, "cudaMemGetInfo")
    _, free, total = res
    return (total - free) / MIB, total / MIB


class TrtRunner:
    """Runs a single-input engine. Create, use and close it on one thread."""

    def __init__(self, engine: Path | bytes):
        self._ptrs: list[int] = []
        self._io: dict[str, tuple[int, np.ndarray]] = {}
        self._stream = self._context = self._engine = self._runtime = None
        try:
            used_before, self.mem_total_mb = device_memory_mb()
            t0 = time.perf_counter()
            self._logger = trt.Logger(trt.Logger.WARNING)
            self._runtime = trt.Runtime(self._logger)
            blob = engine.read_bytes() if isinstance(engine, Path) else engine
            self._engine = self._runtime.deserialize_cuda_engine(blob)
            if self._engine is None:
                raise RuntimeError("Failed to deserialize the TensorRT engine")
            self._context = self._engine.create_execution_context()
            self.load_ms = (time.perf_counter() - t0) * 1000.0

            err, self._stream = cudart.cudaStreamCreate()
            check_cuda(err, "cudaStreamCreate")
            inputs: list[str] = []
            for i in range(self._engine.num_io_tensors):
                name = self._engine.get_tensor_name(i)
                shape = tuple(int(d) for d in self._engine.get_tensor_shape(name))
                host = np.empty(shape, dtype=np.dtype(trt.nptype(self._engine.get_tensor_dtype(name))))
                err, ptr = cudart.cudaMalloc(host.nbytes)
                check_cuda(err, f"cudaMalloc({name})")
                self._ptrs.append(ptr)
                self._context.set_tensor_address(name, ptr)
                self._io[name] = (ptr, host)
                if self._engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                    inputs.append(name)
            if len(inputs) != 1:
                raise RuntimeError(f"Expected one engine input, found {inputs}")
            self.input_name = inputs[0]
            self.output_names = [n for n in self._io if n != self.input_name]
            self.mem_used_mb, _ = device_memory_mb()
            self.mem_engine_mb = self.mem_used_mb - used_before
        except Exception:
            self.close()
            raise

    def infer(self, image: np.ndarray) -> dict[str, np.ndarray]:
        """Upload, run and download. The returned arrays are copies."""
        kinds = cudart.cudaMemcpyKind
        ptr, host = self._io[self.input_name]
        if image.shape != host.shape or image.dtype != host.dtype:
            raise ValueError(f"Expected {host.shape} {host.dtype}, got {image.shape} {image.dtype}")
        np.copyto(host, image)
        check_cuda(
            cudart.cudaMemcpyAsync(ptr, host.ctypes.data, host.nbytes, kinds.cudaMemcpyHostToDevice, self._stream),
            "H2D",
        )
        if not self._context.execute_async_v3(self._stream):
            raise RuntimeError("execute_async_v3 failed")
        for name in self.output_names:
            ptr, host = self._io[name]
            check_cuda(
                cudart.cudaMemcpyAsync(host.ctypes.data, ptr, host.nbytes, kinds.cudaMemcpyDeviceToHost, self._stream),
                f"D2H({name})",
            )
        check_cuda(cudart.cudaStreamSynchronize(self._stream), "cudaStreamSynchronize")
        return {n: self._io[n][1].copy() for n in self.output_names}

    def close(self) -> None:
        for ptr in self._ptrs:
            cudart.cudaFree(ptr)
        self._ptrs.clear()
        if self._stream:
            cudart.cudaStreamDestroy(self._stream)
        self._stream = self._context = self._engine = self._runtime = None

    def __enter__(self) -> TrtRunner:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
