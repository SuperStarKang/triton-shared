"""
PIM config generation helpers.

Primary API
-----------
get_pim_mm_configs(m, n, k, ndpu)
    Generate the (BLOCK_M, BLOCK_N, BLOCK_K, ACTIVE_DPUS) config list for use
    with @triton.autotune. Pass the result directly as the `configs` argument:

        @triton.autotune(
            configs=get_pim_mm_configs(M, N, K, ndpu=2560),
            key=["M", "N", "K"],
        )
        @triton.jit
        def my_kernel(..., BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                      BLOCK_K: tl.constexpr, ACTIVE_DPUS: tl.constexpr):
            ...

    Runtime policy:
      1. If TRITON_PIM_LLM_PLANNER=1, PIMNativeAutotuner invokes the planner
         inside the autotune cache-miss path.  This helper only provides the
         fallback/static config space.
      2. Use an offline LUT best config
         when available.
      3. If no LUT exists, fall back to the default Triton autotune search space.

    When M/N/K are not yet known at decoration time, use
    make_pim_mm_config_factory(...) or expand_with_active_dpus(...) instead.

make_pim_mm_config_factory(m_name="M", n_name="N", k_name="K", ndpu=0)
    Runtime-shape-aware config factory for use with @triton.autotune.
    The returned callable accepts the current kernel argument dict and builds
    a config list via get_pim_mm_configs().

expand_with_active_dpus(configs)
    Decorator-time helper: adds ACTIVE_DPUS variants to each config that does
    not already declare it.  Use when M/N/K are unknown at decoration time.
"""

import os
import triton
try:
    from .pim_autotune import _dpu_candidates, ensure_lut_cache, get_best_config_lut
    from .pim_llm_planner import select_pim_mm_configs
except ImportError:
    # Fallback for scripts that import pim_config directly via sys.path
    # rather than through the triton.backends.triton_shared package.
    from pim_autotune import _dpu_candidates, ensure_lut_cache, get_best_config_lut  # type: ignore[no-redef]
    from pim_llm_planner import select_pim_mm_configs  # type: ignore[no-redef]

# Default block size candidates (BM, BK, BN) when no LUT data is available.
_DEFAULT_BLOCK_SIZES = [
    (64,  64,  32),
    (128, 64,  32),
    (128, 128, 32),
    (128, 128, 64),
]

# Default ACTIVE_DPUS candidates used at decorator-time (M/N/K unknown).
# Matches _MIN_ACTIVE_DPUS floor defined in pim_autotune.
_DEFAULT_ACTIVE_DPUS = [256, 512, 1024, 2048]


def _ndpu_budget() -> int:
    """Return the maximum DPU count from TRITON_PIM_NDPU (default 2560)."""
    env = os.getenv("TRITON_PIM_NDPU", "")
    v = int(env) if env else 2560
    return max(1, v)


def get_pim_mm_configs(m: int, n: int, k: int, ndpu: int = 0) -> list:
    """Return triton.Config candidates covering (BLOCK_M, BLOCK_N, BLOCK_K, ACTIVE_DPUS).

    This is the **primary entry point** for runtime config selection.
    Pass the result directly to @triton.autotune(configs=...).

    Args:
        m, n, k: GEMM dimensions.  Used to compute total_tiles and to look up
                 prior sweep data from the pim_autotune disk cache.
        ndpu:    Hardware DPU budget (upper bound on ACTIVE_DPUS candidates).
                 0 → read TRITON_PIM_NDPU env var (default 2560).

    Strategy:
      1. Return the offline LUT best config when available.
      2. If LUT generation or lookup fails, return the default online config
         search space.

    LLM planner candidates are intentionally not generated here.  They are
    generated inside PIMNativeAutotuner.run() after the per-shape best-config
    cache has missed.
    """
    if ndpu <= 0:
        ndpu = _ndpu_budget()

    return get_pim_mm_fallback_configs(m, n, k, ndpu, lut_best=get_best_config_lut(m, n, k, ndpu))


def get_pim_llm_planner_configs(
    m: int,
    n: int,
    k: int,
    ndpu: int = 0,
    lut_best=None,
    round_index: int = 1,
    total_rounds: int = 1,
    round_feedback=None,
):
    if ndpu <= 0:
        ndpu = _ndpu_budget()
    return select_pim_mm_configs(
        m, n, k, ndpu,
        _DEFAULT_BLOCK_SIZES,
        _dpu_candidates,
        lut_best=lut_best,
        round_index=round_index,
        total_rounds=total_rounds,
        round_feedback=round_feedback,
    )


def get_pim_mm_fallback_configs(m: int, n: int, k: int, ndpu: int = 0, lut_best=None) -> list:
    if ndpu <= 0:
        ndpu = _ndpu_budget()

    best = lut_best
    if best is None:
        try:
            ensure_lut_cache(m, n, k, ndpu)
            best = get_best_config_lut(m, n, k, ndpu)
        except (FileNotFoundError, RuntimeError) as exc:
            print(
                f"[PIM autotune] LUT generation unavailable ({exc}); "
                "falling back to default online config space",
                flush=True,
            )

    if best:
        return [triton.Config({
            "BLOCK_M": best["bm"],
            "BLOCK_N": best["bn"],
            "BLOCK_K": best["bk"],
            "ACTIVE_DPUS": best["active_dpus"],
        })]

    configs = []
    for bm, bk, bn in _DEFAULT_BLOCK_SIZES:
        total_tiles = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
        for dpus in _dpu_candidates(ndpu, total_tiles):
            configs.append(triton.Config({
                "BLOCK_M": bm,
                "BLOCK_N": bn,
                "BLOCK_K": bk,
                "ACTIVE_DPUS": dpus,
            }))

    return configs


# Backward-compatible alias (Path 1 callers).
get_configs = get_pim_mm_configs


def make_pim_mm_config_factory(m_name: str = "M", n_name: str = "N",
                               k_name: str = "K", ndpu: int = 0):
    """Return a callable(args)->List[triton.Config] for @triton.autotune.

    Triton's autotune decorator normally receives a static config list at
    decoration time, but GEMM dimensions M/N/K are only known at call time.
    This helper defers config generation until the first call for a given shape.

    Example:
        @triton.autotune(
            configs=make_pim_mm_config_factory("M", "N", "K"),
            key=["M", "N", "K"],
        )
        @triton.jit
        def kernel(..., M, N, K,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                   BLOCK_K: tl.constexpr, ACTIVE_DPUS: tl.constexpr):
            ...
    """

    def factory(args: dict) -> list:
        try:
            m = int(args[m_name])
            n = int(args[n_name])
            k = int(args[k_name])
        except KeyError as e:
            raise KeyError(
                f"Missing GEMM dimension '{e.args[0]}' while building PIM autotune configs"
            ) from e
        return get_pim_mm_configs(m, n, k, ndpu=ndpu)

    return factory


def expand_with_active_dpus(configs: list) -> list:
    """Add ACTIVE_DPUS variants to configs that lack it.

    Decorator-time helper for @triton.autotune when M/N/K are not yet known.
    If a config already declares ACTIVE_DPUS it is kept unchanged; otherwise
    one variant is generated per _DEFAULT_ACTIVE_DPUS value.

    Prefer get_pim_mm_configs(m, n, k) when dimensions are known at decoration
    time — it produces a tighter, cache-warm config space.
    """
    result = []
    for cfg in configs:
        if "ACTIVE_DPUS" in cfg.kwargs:
            result.append(cfg)
        else:
            for dpus in _DEFAULT_ACTIVE_DPUS:
                result.append(triton.Config(
                    {**cfg.kwargs, "ACTIVE_DPUS": dpus},
                    num_warps=cfg.num_warps,
                    num_stages=cfg.num_stages,
                ))
    return result if result else configs
