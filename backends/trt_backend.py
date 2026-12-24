"""NVIDIA TensorRT 10.3 backend for Edge Face & DMS (Jetson Orin J30 / J40).

Uses host-mounted TensorRT Python bindings + libcudart via ctypes (zero torch,
zero pycuda). Supports multi-output engines (YuNet 12 outputs, FaceMesh 2 outputs)
and accepts either pre-built `.engine`/`.plan` files or builds FP16 engines on
first boot from static opset-17 `.onnx` models.
"""
from __future__ import annotations

import atexit
import ctypes
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from backends.base import FaceBackend, FaceBackendError

_CUDA_MEMCPY_H2D = 1
_CUDA_MEMCPY_D2H = 2

_IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(3, 1, 1)


class _CudaRt:
    def __init__(self) -> None:
        lib = None
        for cand in ("libcudart.so.12", "libcudart.so.11.0", "libcudart.so"):
            try:
                lib = ctypes.CDLL(cand)
                break
            except OSError:
                continue
        if lib is None:
            raise FaceBackendError("Could not load libcudart.so")
        self.lib = lib
        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaMalloc.restype = ctypes.c_int
        self.lib.cudaFree.argtypes = [ctypes.c_void_p]
        self.lib.cudaFree.restype = ctypes.c_int
        self.lib.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
        self.lib.cudaHostAlloc.restype = ctypes.c_int
        self.lib.cudaFreeHost.argtypes = [ctypes.c_void_p]
        self.lib.cudaFreeHost.restype = ctypes.c_int
        self.lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.lib.cudaStreamCreate.restype = ctypes.c_int
        self.lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamDestroy.restype = ctypes.c_int
        self.lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamSynchronize.restype = ctypes.c_int
        self.lib.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
        ]
        self.lib.cudaMemcpyAsync.restype = ctypes.c_int

    def _check(self, err: int, op: str) -> None:
        if err != 0:
            raise FaceBackendError(f"{op} failed with CUDA error {err}")

    def malloc(self, nbytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p()
        self._check(self.lib.cudaMalloc(ctypes.byref(ptr), nbytes), "cudaMalloc")
        return ptr

    def host_alloc(self, nbytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p()
        self._check(self.lib.cudaHostAlloc(ctypes.byref(ptr), nbytes, 0), "cudaHostAlloc")
        return ptr

    def create_stream(self) -> ctypes.c_void_p:
        stream = ctypes.c_void_p()
        self._check(self.lib.cudaStreamCreate(ctypes.byref(stream)), "cudaStreamCreate")
        return stream


class _TrtEngineRunner:
    def __init__(self, model_path: str, cudart: _CudaRt, logger) -> None:
        import tensorrt as trt

        self._cudart = cudart
        engine_bytes = self._load_or_build_engine(model_path, trt, logger)
        runtime = trt.Runtime(logger)
        self.engine = runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is None:
            raise FaceBackendError(f"Failed to deserialize TRT engine: {model_path}")
        self.context = self.engine.create_execution_context()
        self.stream = cudart.create_stream()
        self.tensors: Dict[str, dict] = {}
        self.input_name: Optional[str] = None
        self.output_names: List[str] = []

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
            h_ptr = cudart.host_alloc(nbytes)
            d_ptr = cudart.malloc(nbytes)
            raw = (ctypes.c_uint8 * nbytes).from_address(int(h_ptr.value))
            h_arr = np.frombuffer(raw, dtype=np.uint8).view(dtype).reshape(shape)
            self.context.set_tensor_address(name, int(d_ptr.value))
            self.tensors[name] = {
                "shape": shape, "dtype": dtype, "nbytes": nbytes,
                "h_ptr": h_ptr, "d_ptr": d_ptr, "host": h_arr,
            }
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_name = name
            else:
                self.output_names.append(name)

    @staticmethod
    def _load_or_build_engine(model_path: str, trt, logger) -> bytes:
        p = Path(model_path)
        if not p.is_file():
            raise FileNotFoundError(f"TRT/ONNX model not found: {model_path}")
        if p.suffix.lower() in (".engine", ".plan", ".trt"):
            return p.read_bytes()
        # Cache compiled FP16 engine alongside ONNX or in /tmp/trt-cache
        cache_dir = Path(os.environ.get("TRT_CACHE_DIR", "/tmp/trt-cache"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"{p.stem}.fp16.engine"
        if cache_file.is_file():
            return cache_file.read_bytes()
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, logger)
        if not parser.parse(p.read_bytes()):
            errs = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise FaceBackendError(f"TRT ONNX parse failed for {p}: {errs}")
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 << 20)
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise FaceBackendError(f"TRT FP16 engine build failed for {p}")
        data = bytes(plan)
        try:
            cache_file.write_bytes(data)
        except OSError:
            pass
        return data

    def infer(self, inp: np.ndarray) -> List[np.ndarray]:
        assert self.input_name is not None
        tin = self.tensors[self.input_name]
        arr = np.ascontiguousarray(inp.astype(tin["dtype"], copy=False))
        np.copyto(tin["host"], arr, casting="no")
        self._cudart._check(
            self._cudart.lib.cudaMemcpyAsync(tin["d_ptr"], tin["h_ptr"], tin["nbytes"], _CUDA_MEMCPY_H2D, self.stream),
            "cudaMemcpyAsync(H2D)",
        )
        if not self.context.execute_async_v3(int(self.stream.value)):
            raise FaceBackendError("TensorRT execute_async_v3 returned false")
        for name in self.output_names:
            tout = self.tensors[name]
            self._cudart._check(
                self._cudart.lib.cudaMemcpyAsync(tout["h_ptr"], tout["d_ptr"], tout["nbytes"], _CUDA_MEMCPY_D2H, self.stream),
                "cudaMemcpyAsync(D2H)",
            )
        self._cudart._check(self._cudart.lib.cudaStreamSynchronize(self.stream), "cudaStreamSynchronize")
        return [self.tensors[name]["host"].astype(np.float32, copy=True) for name in self.output_names]

    def close(self) -> None:
        for t in self.tensors.values():
            try:
                self._cudart.lib.cudaFree(t["d_ptr"])
            except Exception:
                pass
            try:
                self._cudart.lib.cudaFreeHost(t["h_ptr"])
            except Exception:
                pass
        self.tensors.clear()
        if self.stream is not None:
            try:
                self._cudart.lib.cudaStreamDestroy(self.stream)
            except Exception:
                pass
            self.stream = None
        self.context = None
        self.engine = None


class TensorRtFaceBackend(FaceBackend):
    def __init__(self) -> None:
        self._cudart: Optional[_CudaRt] = None
        self._runners: Dict[str, _TrtEngineRunner] = {}
        self._lock = threading.Lock()
        self._closed = False

    @property
    def name(self) -> str:
        return "tensorrt"

    def load(self, mode: str, model_paths: Dict[str, str]) -> None:
        import tensorrt as trt

        logger = trt.Logger(trt.Logger.WARNING)
        self._cudart = _CudaRt()
        required = ["yunet", "fairface"] if mode == "attributes" else ["yunet", "facemesh"]
        optional = [] if mode == "attributes" else ["headpose"]
        try:
            for key in required:
                if key not in model_paths or not model_paths[key]:
                    raise ValueError(f"Missing required model path '{key}' for mode='{mode}'")
                self._runners[key] = _TrtEngineRunner(model_paths[key], self._cudart, logger)
            for key in optional:
                if model_paths.get(key):
                    self._runners[key] = _TrtEngineRunner(model_paths[key], self._cudart, logger)
        except Exception:
            self.close()
            raise
        atexit.register(self.close)

    def _run(self, key: str, nchw: np.ndarray) -> List[np.ndarray]:
        runner = self._runners.get(key)
        if runner is None:
            raise FaceBackendError(f"TRT runner '{key}' is not loaded")
        with self._lock:
            return runner.infer(nchw)

    def infer_yunet(self, rgb_640: np.ndarray) -> List[np.ndarray]:
        chw = rgb_640.transpose(2, 0, 1).astype(np.float32)
        return self._run("yunet", np.expand_dims(chw, 0))

    def infer_fairface(self, rgb_224: np.ndarray) -> np.ndarray:
        chw = (rgb_224.transpose(2, 0, 1).astype(np.float32) - _IMAGENET_MEAN) / _IMAGENET_STD
        return self._run("fairface", np.expand_dims(chw, 0))[0].reshape(-1)

    def infer_facemesh(self, rgb_192: np.ndarray) -> List[np.ndarray]:
        chw = rgb_192.transpose(2, 0, 1).astype(np.float32) / 255.0
        return self._run("facemesh", np.expand_dims(chw, 0))

    def infer_headpose(self, rgb_224: np.ndarray) -> np.ndarray:
        chw = (rgb_224.transpose(2, 0, 1).astype(np.float32) - _IMAGENET_MEAN) / _IMAGENET_STD
        return self._run("headpose", np.expand_dims(chw, 0))[0].reshape(-1)

    def has_headpose(self) -> bool:
        return "headpose" in self._runners

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for key, runner in list(self._runners.items()):
            runner.close()
            self._runners.pop(key, None)
