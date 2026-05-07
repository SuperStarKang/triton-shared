import ctypes
import os
from pathlib import Path

_LIB = None


def _default_upmem_pgemm_root() -> Path:
    return Path(__file__).resolve().parents[1] / "vendors" / "upmem" / "pgemm"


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


def _load_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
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
    return lib.triton_pim_init(dpu_binary_path.encode(), nr_of_dpus)


def pim_finalize():
    lib = _load_lib()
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
    """Call triton_pim_kernel_launch via the struct-based ABI.

    The runtime uses plan.upmem.active_dpus directly for the launch.
    """
    lib = _load_lib()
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
