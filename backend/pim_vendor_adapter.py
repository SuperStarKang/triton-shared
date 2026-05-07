"""Vendor adapter wrappers for the PIMBackend package model."""

from __future__ import annotations

import ctypes
import hashlib
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from .pim_abi import (
        PIMBinaryConstraints,
        PIMBinaryInfo,
        PIMCallStats,
        PIMCapability,
        PIMLaunchPlan,
        PIM_DTYPE_INT8,
        PIM_DTYPE_INT32,
        PIM_LAYOUT_ROW_MAJOR,
        decode_c_string,
    )
    from .pim_common_plan import PIMCommonPlan
    from .pim_vendor_package import VendorPackage
except ImportError:
    from pim_abi import (  # type: ignore[no-redef]
        PIMBinaryConstraints,
        PIMBinaryInfo,
        PIMCallStats,
        PIMCapability,
        PIMLaunchPlan,
        PIM_DTYPE_INT8,
        PIM_DTYPE_INT32,
        PIM_LAYOUT_ROW_MAJOR,
        decode_c_string,
    )
    from pim_common_plan import PIMCommonPlan  # type: ignore[no-redef]
    from pim_vendor_package import VendorPackage  # type: ignore[no-redef]


class VendorAdapterError(RuntimeError):
    pass


class BaseVendorAdapter:
    def init(self) -> None:
        raise NotImplementedError

    def query_capability(self) -> Dict[str, Any]:
        raise NotImplementedError

    def query_binaries(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def query_constraints(self, binary_id: str) -> Dict[str, Any]:
        raise NotImplementedError

    def launch_matmul(self, a: Any, b: Any, c: Any, plan: PIMCommonPlan) -> Dict[str, Any]:
        raise NotImplementedError

    def finalize(self) -> None:
        pass

    def adapter_hash(self) -> str:
        raise NotImplementedError

    def binary_hash(self, binary_path: str) -> str:
        return _file_hash(binary_path)


class CtypesVendorAdapter(BaseVendorAdapter):
    def __init__(self, package: VendorPackage):
        if package.adapter_path is None:
            raise VendorAdapterError("ctypes adapter requires an adapter library path")
        self.package = package
        self.lib = ctypes.CDLL(str(package.adapter_path))
        self._bind()

    def _bind(self) -> None:
        self.lib.pim_adapter_init.argtypes = [ctypes.c_char_p]
        self.lib.pim_adapter_init.restype = ctypes.c_int
        self.lib.pim_adapter_query_capability.argtypes = [ctypes.POINTER(PIMCapability)]
        self.lib.pim_adapter_query_capability.restype = ctypes.c_int
        self.lib.pim_adapter_query_binaries.argtypes = [
            ctypes.POINTER(PIMBinaryInfo),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        self.lib.pim_adapter_query_binaries.restype = ctypes.c_int
        self.lib.pim_adapter_query_constraints.argtypes = [ctypes.c_char_p, ctypes.POINTER(PIMBinaryConstraints)]
        self.lib.pim_adapter_query_constraints.restype = ctypes.c_int
        self.lib.pim_adapter_launch_matmul.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(PIMLaunchPlan),
            ctypes.POINTER(PIMCallStats),
        ]
        self.lib.pim_adapter_launch_matmul.restype = ctypes.c_int
        if hasattr(self.lib, "pim_adapter_finalize"):
            self.lib.pim_adapter_finalize.argtypes = []
            self.lib.pim_adapter_finalize.restype = None

    def init(self) -> None:
        rc = self.lib.pim_adapter_init(str(self.package.root).encode("utf-8"))
        if rc != 0:
            raise VendorAdapterError(f"pim_adapter_init failed: {rc}")

    def query_capability(self) -> Dict[str, Any]:
        out = PIMCapability()
        rc = self.lib.pim_adapter_query_capability(ctypes.byref(out))
        if rc != 0:
            raise VendorAdapterError(f"pim_adapter_query_capability failed: {rc}")
        return _capability_to_dict(out)

    def query_binaries(self) -> List[Dict[str, Any]]:
        max_count = 64
        array = (PIMBinaryInfo * max_count)()
        actual = ctypes.c_uint32(0)
        rc = self.lib.pim_adapter_query_binaries(array, max_count, ctypes.byref(actual))
        if rc != 0:
            raise VendorAdapterError(f"pim_adapter_query_binaries failed: {rc}")
        return [_binary_to_dict(array[i]) for i in range(min(actual.value, max_count))]

    def query_constraints(self, binary_id: str) -> Dict[str, Any]:
        out = PIMBinaryConstraints()
        rc = self.lib.pim_adapter_query_constraints(binary_id.encode("utf-8"), ctypes.byref(out))
        if rc != 0:
            raise VendorAdapterError(f"pim_adapter_query_constraints failed for {binary_id}: {rc}")
        return _constraints_to_dict(out)

    def launch_matmul(self, a: Any, b: Any, c: Any, plan: PIMCommonPlan) -> Dict[str, Any]:
        stats = PIMCallStats()
        launch_plan = plan.to_launch_plan()
        rc = self.lib.pim_adapter_launch_matmul(
            _as_void_p(a),
            _as_void_p(b),
            _as_void_p(c),
            ctypes.byref(launch_plan),
            ctypes.byref(stats),
        )
        if rc != 0:
            raise VendorAdapterError(f"pim_adapter_launch_matmul failed: {rc}")
        return _stats_to_dict(stats)

    def finalize(self) -> None:
        if hasattr(self.lib, "pim_adapter_finalize"):
            self.lib.pim_adapter_finalize()

    def adapter_hash(self) -> str:
        return _file_hash(str(self.package.adapter_path))


class MockVendorAdapter(BaseVendorAdapter):
    """Deterministic hardware-free adapter for PIMBackend tests."""

    binary_id = "mock_gemm_int8_i32_v1"

    def __init__(self, package: VendorPackage):
        self.package = package

    def init(self) -> None:
        return None

    def query_capability(self) -> Dict[str, Any]:
        return {
            "schema_version": 1,
            "vendor_id": self.package.vendor_id,
            "vendor_name": self.package.vendor,
            "max_workers": 2048,
            "max_tasklets_per_worker": 16,
            "worker_local_memory_bytes": 65536,
            "worker_private_memory_bytes": 512 * 1024 * 1024,
            "alignment_bytes": 8,
        }

    def query_binaries(self) -> List[Dict[str, Any]]:
        return [{
            "binary_id": self.binary_id,
            "op": "matmul",
            "binary_path": "mock://gemm_int8_i32",
            "input_dtype": PIM_DTYPE_INT8,
            "weight_dtype": PIM_DTYPE_INT8,
            "output_dtype": PIM_DTYPE_INT32,
            "input_layouts": PIM_LAYOUT_ROW_MAJOR,
            "weight_layouts": PIM_LAYOUT_ROW_MAJOR,
            "output_layouts": PIM_LAYOUT_ROW_MAJOR,
        }]

    def query_constraints(self, binary_id: str) -> Dict[str, Any]:
        if binary_id != self.binary_id:
            raise VendorAdapterError(f"unknown mock binary_id: {binary_id}")
        return {
            "min_tile_m": 32,
            "max_tile_m": 256,
            "min_tile_n": 16,
            "max_tile_n": 64,
            "min_tile_k": 64,
            "max_tile_k": 256,
            "tile_m_power_of_two": True,
            "tile_n_power_of_two": True,
            "tile_k_power_of_two": True,
            "min_worker_count": 1,
            "max_worker_count": 2048,
            "supported_tasklets_mask": (1 << 8) | (1 << 16),
            "requires_aligned_buffers": True,
            "alignment_bytes": 8,
        }

    def launch_matmul(self, a: Any, b: Any, c: Any, plan: PIMCommonPlan) -> Dict[str, Any]:
        del a, b, c
        m_tiles = math.ceil(plan.m / plan.tile_m)
        n_tiles = math.ceil(plan.n / plan.tile_n)
        work_items = max(1, m_tiles * n_tiles)
        waves = max(1, math.ceil(work_items / max(1, plan.worker_count)))
        h2d_bytes = plan.m * plan.k + plan.k * plan.n
        d2h_bytes = plan.m * plan.n * 4
        packing_penalty = (plan.tile_m * plan.tile_n) / 4096.0
        worker_penalty = 1.0 + max(0, plan.worker_count - 1024) / 4096.0
        pack_ms = (h2d_bytes / 1.0e7) * (1.0 + packing_penalty) * worker_penalty
        h2d_ms = h2d_bytes / 2.0e7
        compute_ms = (plan.m * plan.n * plan.k) / (max(1, plan.worker_count) * 8.0e6) * waves
        d2h_ms = d2h_bytes / 3.0e7
        scatter_ms = (work_items / 1024.0) + (plan.tasklets_per_worker / 64.0)
        total_ms = pack_ms + h2d_ms + compute_ms + d2h_ms + scatter_ms
        return {
            "total_ms": total_ms,
            "pack_ms": pack_ms,
            "h2d_ms": h2d_ms,
            "compute_ms": compute_ms,
            "d2h_ms": d2h_ms,
            "scatter_ms": scatter_ms,
            "h2d_bytes": h2d_bytes,
            "d2h_bytes": d2h_bytes,
            "worker_count": plan.worker_count,
            "waves": waves,
        }

    def adapter_hash(self) -> str:
        return "mock-adapter-v1"

    def binary_hash(self, binary_path: str) -> str:
        del binary_path
        return "mock-binary-v1"


def load_vendor_adapter(package: VendorPackage) -> BaseVendorAdapter:
    if package.adapter_library == "__python_mock__" or package.vendor.upper() == "MOCK":
        adapter: BaseVendorAdapter = MockVendorAdapter(package)
    else:
        adapter = CtypesVendorAdapter(package)
    adapter.init()
    return adapter


def _capability_to_dict(item: PIMCapability) -> Dict[str, Any]:
    return {
        "schema_version": int(item.schema_version),
        "vendor_id": int(item.vendor_id),
        "vendor_name": decode_c_string(item.vendor_name),
        "max_workers": int(item.max_workers),
        "max_tasklets_per_worker": int(item.max_tasklets_per_worker),
        "worker_local_memory_bytes": int(item.worker_local_memory_bytes),
        "worker_private_memory_bytes": int(item.worker_private_memory_bytes),
        "alignment_bytes": int(item.alignment_bytes),
    }


def _binary_to_dict(item: PIMBinaryInfo) -> Dict[str, Any]:
    return {
        "binary_id": decode_c_string(item.binary_id),
        "op": decode_c_string(item.op),
        "binary_path": decode_c_string(item.binary_path),
        "input_dtype": int(item.input_dtype),
        "weight_dtype": int(item.weight_dtype),
        "output_dtype": int(item.output_dtype),
        "input_layouts": int(item.input_layouts),
        "weight_layouts": int(item.weight_layouts),
        "output_layouts": int(item.output_layouts),
    }


def _constraints_to_dict(item: PIMBinaryConstraints) -> Dict[str, Any]:
    return {
        "min_tile_m": int(item.min_tile_m),
        "max_tile_m": int(item.max_tile_m),
        "min_tile_n": int(item.min_tile_n),
        "max_tile_n": int(item.max_tile_n),
        "min_tile_k": int(item.min_tile_k),
        "max_tile_k": int(item.max_tile_k),
        "tile_m_power_of_two": bool(item.tile_m_power_of_two),
        "tile_n_power_of_two": bool(item.tile_n_power_of_two),
        "tile_k_power_of_two": bool(item.tile_k_power_of_two),
        "min_worker_count": int(item.min_worker_count),
        "max_worker_count": int(item.max_worker_count),
        "supported_tasklets_mask": int(item.supported_tasklets_mask),
        "requires_aligned_buffers": bool(item.requires_aligned_buffers),
        "alignment_bytes": int(item.alignment_bytes),
    }


def _stats_to_dict(item: PIMCallStats) -> Dict[str, Any]:
    return {
        "total_ms": float(item.total_ms),
        "pack_ms": float(item.pack_ms),
        "h2d_ms": float(item.h2d_ms),
        "compute_ms": float(item.compute_ms),
        "d2h_ms": float(item.d2h_ms),
        "scatter_ms": float(item.scatter_ms),
        "h2d_bytes": int(item.h2d_bytes),
        "d2h_bytes": int(item.d2h_bytes),
        "worker_count": int(item.worker_count),
        "waves": int(item.waves),
    }


def _as_void_p(value: Any) -> ctypes.c_void_p:
    if value is None:
        return ctypes.c_void_p()
    if isinstance(value, int):
        return ctypes.c_void_p(value)
    if hasattr(value, "data_ptr"):
        return ctypes.c_void_p(int(value.data_ptr()))
    return ctypes.cast(value, ctypes.c_void_p)


def _file_hash(path: Optional[str]) -> str:
    if not path:
        return ""
    if str(path).startswith("mock://"):
        return str(path)
    p = Path(path)
    if not p.exists():
        return f"missing:{p}"
    digest = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
