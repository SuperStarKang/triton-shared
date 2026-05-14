"""Vendor-neutral PIM adapter ABI definitions.

This module is the Python side of the PIM adapter contract.  The common
Triton/PIM code uses these enums, bitmasks, and ctypes structs instead of
vendor-specific names such as UPMEM DPU or AiMX channel.
"""

from __future__ import annotations

import ctypes
from typing import Dict, Iterable, List


PIM_DTYPE_INVALID = 0
PIM_DTYPE_INT8 = 1
PIM_DTYPE_INT16 = 2
PIM_DTYPE_INT32 = 3
PIM_DTYPE_FP16 = 4
PIM_DTYPE_FP32 = 5
PIM_DTYPE_BF16 = 6

PIM_LAYOUT_ROW_MAJOR = 1 << 0
PIM_LAYOUT_COL_MAJOR = 1 << 1
PIM_LAYOUT_VENDOR_PACKED = 1 << 2


_DTYPE_TO_ABI: Dict[str, int] = {
    "int8": PIM_DTYPE_INT8,
    "torch.int8": PIM_DTYPE_INT8,
    "int16": PIM_DTYPE_INT16,
    "torch.int16": PIM_DTYPE_INT16,
    "int32": PIM_DTYPE_INT32,
    "torch.int32": PIM_DTYPE_INT32,
    "fp16": PIM_DTYPE_FP16,
    "float16": PIM_DTYPE_FP16,
    "torch.float16": PIM_DTYPE_FP16,
    "fp32": PIM_DTYPE_FP32,
    "float32": PIM_DTYPE_FP32,
    "torch.float32": PIM_DTYPE_FP32,
    "bf16": PIM_DTYPE_BF16,
    "bfloat16": PIM_DTYPE_BF16,
    "torch.bfloat16": PIM_DTYPE_BF16,
}

_ABI_TO_DTYPE: Dict[int, str] = {
    PIM_DTYPE_INVALID: "invalid",
    PIM_DTYPE_INT8: "int8",
    PIM_DTYPE_INT16: "int16",
    PIM_DTYPE_INT32: "int32",
    PIM_DTYPE_FP16: "fp16",
    PIM_DTYPE_FP32: "fp32",
    PIM_DTYPE_BF16: "bf16",
}

_LAYOUT_TO_MASK: Dict[str, int] = {
    "row_major": PIM_LAYOUT_ROW_MAJOR,
    "col_major": PIM_LAYOUT_COL_MAJOR,
    "vendor_packed": PIM_LAYOUT_VENDOR_PACKED,
}

_MASK_TO_LAYOUT: Dict[int, str] = {
    PIM_LAYOUT_ROW_MAJOR: "row_major",
    PIM_LAYOUT_COL_MAJOR: "col_major",
    PIM_LAYOUT_VENDOR_PACKED: "vendor_packed",
}


class PIMCapability(ctypes.Structure):
    _fields_ = [
        ("vendor_id", ctypes.c_uint32),
        ("vendor_name", ctypes.c_char * 64),
        ("max_workers", ctypes.c_uint32),
        ("max_tasklets_per_worker", ctypes.c_uint32),
        ("worker_local_memory_bytes", ctypes.c_uint64),
        ("worker_private_memory_bytes", ctypes.c_uint64),
        ("alignment_bytes", ctypes.c_uint32),
    ]


class PIMBinaryInfo(ctypes.Structure):
    _fields_ = [
        ("binary_id", ctypes.c_char * 128),
        ("op", ctypes.c_char * 32),
        ("binary_path", ctypes.c_char * 256),
        ("input_dtype", ctypes.c_uint32),
        ("weight_dtype", ctypes.c_uint32),
        ("output_dtype", ctypes.c_uint32),
        ("input_layouts", ctypes.c_uint32),
        ("weight_layouts", ctypes.c_uint32),
        ("output_layouts", ctypes.c_uint32),
    ]


class PIMBinaryConstraints(ctypes.Structure):
    _fields_ = [
        ("min_tile_m", ctypes.c_int64),
        ("max_tile_m", ctypes.c_int64),
        ("min_tile_n", ctypes.c_int64),
        ("max_tile_n", ctypes.c_int64),
        ("min_tile_k", ctypes.c_int64),
        ("max_tile_k", ctypes.c_int64),
        ("tile_m_power_of_two", ctypes.c_uint32),
        ("tile_n_power_of_two", ctypes.c_uint32),
        ("tile_k_power_of_two", ctypes.c_uint32),
        ("min_worker_count", ctypes.c_uint32),
        ("max_worker_count", ctypes.c_uint32),
        ("supported_tasklets_mask", ctypes.c_uint32),
        ("requires_aligned_buffers", ctypes.c_uint32),
        ("alignment_bytes", ctypes.c_uint32),
    ]


class PIMLaunchPlan(ctypes.Structure):
    _fields_ = [
        ("m", ctypes.c_int64),
        ("n", ctypes.c_int64),
        ("k", ctypes.c_int64),
        ("tile_m", ctypes.c_int64),
        ("tile_n", ctypes.c_int64),
        ("tile_k", ctypes.c_int64),
        ("worker_count", ctypes.c_uint32),
        ("tasklets_per_worker", ctypes.c_uint32),
        ("input_dtype", ctypes.c_uint32),
        ("weight_dtype", ctypes.c_uint32),
        ("output_dtype", ctypes.c_uint32),
        ("input_layout", ctypes.c_uint32),
        ("weight_layout", ctypes.c_uint32),
        ("output_layout", ctypes.c_uint32),
        ("binary_id", ctypes.c_char * 128),
    ]


class PIMCallStats(ctypes.Structure):
    _fields_ = [
        ("total_ms", ctypes.c_double),
        ("pack_ms", ctypes.c_double),
        ("h2d_ms", ctypes.c_double),
        ("compute_ms", ctypes.c_double),
        ("d2h_ms", ctypes.c_double),
        ("scatter_ms", ctypes.c_double),
        ("h2d_bytes", ctypes.c_uint64),
        ("d2h_bytes", ctypes.c_uint64),
        ("worker_count", ctypes.c_uint32),
        ("waves", ctypes.c_uint32),
    ]


def dtype_to_abi(dtype: str | int) -> int:
    if isinstance(dtype, int):
        if dtype in _ABI_TO_DTYPE:
            return dtype
        raise ValueError(f"unsupported PIM dtype enum: {dtype}")
    key = str(dtype).lower()
    if key not in _DTYPE_TO_ABI:
        raise ValueError(f"unsupported PIM dtype: {dtype}")
    return _DTYPE_TO_ABI[key]


def abi_to_dtype(dtype: int) -> str:
    return _ABI_TO_DTYPE.get(int(dtype), "invalid")


def layout_to_mask(layout: str | int | Iterable[str]) -> int:
    if isinstance(layout, int):
        return layout
    if isinstance(layout, str):
        layouts = [layout]
    else:
        layouts = list(layout)
    mask = 0
    for item in layouts:
        key = str(item).lower()
        if key not in _LAYOUT_TO_MASK:
            raise ValueError(f"unsupported PIM layout: {item}")
        mask |= _LAYOUT_TO_MASK[key]
    return mask


def mask_to_layouts(mask: int) -> List[str]:
    return [name for bit, name in _MASK_TO_LAYOUT.items() if int(mask) & bit]


def decode_c_string(value) -> str:
    if isinstance(value, bytes):
        raw = value
    else:
        raw = bytes(value)
    return raw.split(b"\0", 1)[0].decode("utf-8", errors="replace")


def set_c_string(obj, field: str, value: str) -> None:
    size = 0
    for field_name, field_type in getattr(obj, "_fields_", []):
        if field_name == field:
            size = ctypes.sizeof(field_type)
            break
    if size <= 0:
        raise AttributeError(f"unknown ctypes string field: {field}")
    encoded = str(value).encode("utf-8")[: max(0, size - 1)]
    setattr(obj, field, encoded + b"\0" * (size - len(encoded)))


def tasklets_supported(mask: int, tasklets: int) -> bool:
    if int(mask) == 0:
        return True
    if tasklets < 0 or tasklets >= 32:
        return False
    return bool(int(mask) & (1 << int(tasklets)))


def is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0
