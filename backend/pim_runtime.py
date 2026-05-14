import ctypes
import os
from pathlib import Path

try:
    from .pim_abi import (
        PIMLaunchPlan,
        PIMCallStats,
        PIM_DTYPE_BF16,
        PIM_DTYPE_FP32,
        PIM_LAYOUT_ROW_MAJOR,
        dtype_to_abi,
        set_c_string,
    )
except ImportError:
    from pim_abi import (  # type: ignore[no-redef]
        PIMLaunchPlan,
        PIMCallStats,
        PIM_DTYPE_BF16,
        PIM_DTYPE_FP32,
        PIM_LAYOUT_ROW_MAJOR,
        dtype_to_abi,
        set_c_string,
    )

_LIB = None


def _default_upmem_pgemm_root() -> Path:
    return Path(__file__).resolve().parents[1] / "vendors" / "upmem" / "pgemm"


def _default_aimx_adapter_path() -> Path:
    return (
        Path(__file__).resolve().parents[1]
        / "vendors" / "aimx" / "adapter" / "libaimx_pim_adapter.so"
    )


def _pim_vendor() -> str:
    return os.getenv("TRITON_PIM_VENDOR", "upmem").lower()


class PimCallStats(ctypes.Structure):
    _fields_ = [
        ("pack_ms",       ctypes.c_double),
        ("h2d_ms",        ctypes.c_double),
        ("compute_ms",    ctypes.c_double),
        ("d2h_ms",        ctypes.c_double),
        ("scatter_ms",    ctypes.c_double),
        ("total_ms",      ctypes.c_double),
        ("active_dpus",   ctypes.c_uint32),
        ("tasks_per_dpu", ctypes.c_uint32),
        ("waves",         ctypes.c_uint32),
    ]
# pim_runtime_plan_t ctypes mirrors — keep in sync with:
#   triton-shared/runtime/pim_runtime_plan.h
#   pgemm/support/triton_pim_launch.h
class _PimCommonPlan(ctypes.Structure):
    _fields_ = [
        ("tile_m",            ctypes.c_int64),
        ("tile_n",            ctypes.c_int64),
        ("tile_k",            ctypes.c_int64),
        ("split_preference",  ctypes.c_int32),
        ("reuse_preference",  ctypes.c_int32),
        ("reduction_hint",    ctypes.c_int32),
        ("layout_requirement",ctypes.c_int32),
        ("prepack_allowed",   ctypes.c_int32),
        ("execution_goal",    ctypes.c_int32),
    ]


class _PimUpmemPlan(ctypes.Structure):
    _fields_ = [
        ("active_dpus",    ctypes.c_uint32),
        ("tasklets",       ctypes.c_uint32),
        ("wave_policy",    ctypes.c_int32),
        ("reuse_policy",   ctypes.c_int32),
        ("reuse_degrade",  ctypes.c_int32),
        ("pack_format",    ctypes.c_int32),
        ("bk_chunk",       ctypes.c_uint32),
        ("alignment",      ctypes.c_uint32),
        ("memory_fit_mode",ctypes.c_int32),
    ]


class PimRuntimePlan(ctypes.Structure):
    _fields_ = [
        ("vendor_id", ctypes.c_uint32),
        ("common",    _PimCommonPlan),
        ("upmem",     _PimUpmemPlan),
    ]

    @staticmethod
    def make(tile_m, tile_k, tile_n,
             active_dpus=0, tasklets=16,
             split_preference=0, reuse_preference=0,
             reduction_hint=0, execution_goal=0,
             reuse_policy=0, pack_format=0,
             alignment=8, bk_chunk=0):
        p = PimRuntimePlan()
        p.vendor_id = 1  # PIM_VENDOR_UPMEM
        p.common.tile_m = tile_m
        p.common.tile_n = tile_n
        p.common.tile_k = tile_k
        p.common.split_preference  = split_preference
        p.common.reuse_preference  = reuse_preference
        p.common.reduction_hint    = reduction_hint
        p.common.execution_goal    = execution_goal
        p.upmem.active_dpus  = active_dpus
        p.upmem.tasklets     = tasklets
        p.upmem.wave_policy  = 0  # GLOBAL_TILE_STATIC
        p.upmem.reuse_policy = reuse_policy
        p.upmem.pack_format  = pack_format
        p.upmem.alignment    = alignment
        p.upmem.bk_chunk     = bk_chunk
        return p


class PimAimxPlan(PIMLaunchPlan):
    """PIMLaunchPlan subclass for AiMX — adds a make() factory matching PimRuntimePlan.make()."""

    @staticmethod
    def make(m, k, n, tile_m, tile_k, tile_n, binary_id,
             input_dtype=PIM_DTYPE_BF16,
             weight_dtype=PIM_DTYPE_BF16,
             output_dtype=PIM_DTYPE_BF16,
             input_layout=PIM_LAYOUT_ROW_MAJOR,
             weight_layout=PIM_LAYOUT_ROW_MAJOR,
             output_layout=PIM_LAYOUT_ROW_MAJOR):
        p = PimAimxPlan()
        p.m = m
        p.n = n
        p.k = k
        p.tile_m = tile_m
        p.tile_n = tile_n
        p.tile_k = tile_k
        p.worker_count = 1
        p.tasklets_per_worker = 1
        p.input_dtype = input_dtype
        p.weight_dtype = weight_dtype
        p.output_dtype = output_dtype
        p.input_layout = input_layout
        p.weight_layout = weight_layout
        p.output_layout = output_layout
        set_c_string(p, "binary_id", binary_id)
        return p


def _load_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    if _pim_vendor() == "aimx":
        lib_path = os.getenv(
            "TRITON_PIM_AIMX_ADAPTER",
            str(_default_aimx_adapter_path()),
        )
        _LIB = ctypes.CDLL(lib_path)
        _LIB.pim_adapter_init.argtypes = [ctypes.c_char_p]
        _LIB.pim_adapter_init.restype = ctypes.c_int
        _LIB.pim_adapter_finalize.argtypes = []
        _LIB.pim_adapter_finalize.restype = None
        _LIB.pim_adapter_launch_matmul.argtypes = [
            ctypes.c_void_p,                    # a
            ctypes.c_void_p,                    # b
            ctypes.c_void_p,                    # c
            ctypes.POINTER(PIMLaunchPlan),      # plan
            ctypes.POINTER(PIMCallStats),       # out_stats (NULL = skip)
        ]
        _LIB.pim_adapter_launch_matmul.restype = ctypes.c_int
    else:
        lib_path = os.getenv(
            "TRITON_PIM_LIB",
            str(_default_upmem_pgemm_root() / "lib" / "libPGEMM.so"),
        )
        _LIB = ctypes.CDLL(lib_path)
        _LIB.triton_pim_init.argtypes = [ctypes.c_char_p, ctypes.c_uint32]
        _LIB.triton_pim_init.restype = ctypes.c_int
        _LIB.triton_pim_finalize.argtypes = []
        _LIB.triton_pim_finalize.restype = None
        _LIB.triton_pim_kernel_launch.argtypes = [
            ctypes.c_void_p,                      # A
            ctypes.c_void_p,                      # B
            ctypes.c_void_p,                      # C
            ctypes.c_uint32,                      # M
            ctypes.c_uint32,                      # K
            ctypes.c_uint32,                      # N
            ctypes.c_uint32,                      # grid_m (0 = auto-compute)
            ctypes.c_uint32,                      # grid_n (0 = auto-compute)
            ctypes.c_char_p,                      # dpu_binary_path
            ctypes.POINTER(PimRuntimePlan),       # plan
            ctypes.c_void_p,                      # out_stats (NULL = skip)
        ]
        _LIB.triton_pim_kernel_launch.restype = ctypes.c_int
    return _LIB


def pim_init(dpu_binary_path, nr_of_dpus):
    lib = _load_lib()
    if _pim_vendor() == "aimx":
        return lib.pim_adapter_init(b"")
    return lib.triton_pim_init(dpu_binary_path.encode(), nr_of_dpus)


def pim_finalize():
    lib = _load_lib()
    if _pim_vendor() == "aimx":
        lib.pim_adapter_finalize()
    else:
        lib.triton_pim_finalize()


def pim_launch(
    a_ptr,
    b_ptr,
    c_ptr,
    m,
    k,
    n,
    bm,
    bk,
    bn,
    dpu_binary_path,
    grid_m=0,
    grid_n=0,
    active_dpus=0,
    reuse_policy=0,
    pack_format=0,
    alignment=8,
):
    """Dispatch matmul to the active PIM vendor.

    UPMEM: calls triton_pim_kernel_launch via PimRuntimePlan.
    AiMX:  calls pim_adapter_launch_matmul via PimAimxPlan.
    """
    lib = _load_lib()
    if _pim_vendor() == "aimx":
        dtype_str = os.getenv("TRITON_PIM_AIMX_DTYPE", "bf16")
        dtype_val = dtype_to_abi(dtype_str)
        binary_id = (
            "aimx_gemm_bf16_bf16" if dtype_val == PIM_DTYPE_BF16
            else "aimx_gemm_f32_f32"
        )
        plan = PimAimxPlan.make(
            m=m, k=k, n=n,
            tile_m=bm, tile_k=bk, tile_n=bn,
            binary_id=binary_id,
            input_dtype=dtype_val,
            weight_dtype=dtype_val,
            output_dtype=dtype_val,
        )
        stats = PIMCallStats()
        ret = lib.pim_adapter_launch_matmul(
            ctypes.c_void_p(a_ptr),
            ctypes.c_void_p(b_ptr),
            ctypes.c_void_p(c_ptr),
            ctypes.byref(plan),
            ctypes.byref(stats),
        )
        if ret != 0:
            raise RuntimeError(f"pim_adapter_launch_matmul failed: {ret}")
        return stats

    plan = PimRuntimePlan.make(
        tile_m=bm, tile_k=bk, tile_n=bn,
        active_dpus=active_dpus,
        reuse_policy=reuse_policy,
        pack_format=pack_format,
        alignment=alignment,
    )
    stats = PimCallStats()
    ret = lib.triton_pim_kernel_launch(
        ctypes.c_void_p(a_ptr),
        ctypes.c_void_p(b_ptr),
        ctypes.c_void_p(c_ptr),
        ctypes.c_uint32(m),
        ctypes.c_uint32(k),
        ctypes.c_uint32(n),
        ctypes.c_uint32(grid_m),
        ctypes.c_uint32(grid_n),
        dpu_binary_path.encode(),
        ctypes.byref(plan),
        ctypes.byref(stats),
    )
    if ret != 0:
        raise RuntimeError(f"triton_pim_kernel_launch failed: {ret}")
    return stats


def triton_pim_matmul_mlir(
    a_ptr, b_ptr, c_ptr,
    m, n, k,
    tile_m, tile_n, tile_k,
    active_dpus,
    dpu_binary_path=None,
):
    """Python-level proxy for the triton_pim_matmul C stub (for testing).

    Mirrors the call that the MLIR-lowered kernel makes to triton_pim_matmul,
    translating the flat args into triton_pim_kernel_launch() directly via ctypes.
    """
    if dpu_binary_path is None:
        dpu_binary_path = os.getenv(
            "TRITON_PIM_DPU_BINARY",
            str(_default_upmem_pgemm_root() / "dpu" / "gemm_dpu_triton"),
        )
    grid_m = (m + tile_m - 1) // tile_m
    grid_n = (n + tile_n - 1) // tile_n
    return pim_launch(
        a_ptr, b_ptr, c_ptr,
        m, k, n,
        tile_m, tile_k, tile_n,
        dpu_binary_path=dpu_binary_path,
        grid_m=grid_m,
        grid_n=grid_n,
        active_dpus=active_dpus,
    )
