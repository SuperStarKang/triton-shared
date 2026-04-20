"""
PIMNativeAutotuner — primary autotune path for PIM GEMM kernels.

This is the **canonical autotune mechanism** for kernels that target UPMEM DPUs.
When TRITON_USE_PIM=1, triton.autotune is replaced by a factory that creates
PIMNativeAutotuner instead of the default Autotuner.

Typical usage
-------------
    from triton_shared.backend.pim_config import get_pim_mm_configs

    @triton.autotune(
        configs=get_pim_mm_configs(M, N, K, ndpu=2560),
        key=["M", "N", "K"],
    )
    @triton.jit
    def pim_matmul_kernel(
        ...,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr, ACTIVE_DPUS: tl.constexpr,
    ):
        ...

Design
------
@triton.autotune selects the best (BLOCK_M, BLOCK_N, BLOCK_K, ACTIVE_DPUS)
combination by actually benchmarking each config.  No separate sweep or
runtime EMA model is needed — the Triton cache persists the winner across runs.

Each config is benchmarked by:
  1. Setting TRITON_PIM_ACTIVE_DPUS = config.kwargs["ACTIVE_DPUS"] in the
     environment so that PimToRuntimeCallsPass bakes that value into the
     compiled kernel binary.  Each distinct ACTIVE_DPUS value gets its own
     binary (different cache key via CPUOptions.hash()).
  2. Calling the kernel once (warmup) then timing it.
  3. Clearing TRITON_PIM_ACTIVE_DPUS after the benchmark so later compilations
     are not pinned to the just-measured DPU count.

TRITON_PIM_NDPU role
--------------------
TRITON_PIM_NDPU is the *hardware budget* upper bound used when generating
ACTIVE_DPUS candidates.  It is NOT baked into the compiled binary.  Set it to
the number of DPUs available on your system; the autotune search space will
stay within that limit via get_pim_mm_configs().

Fallback (no @triton.autotune)
-------------------------------
Kernels compiled without autotune pass whatever active_dpus the lowering stage
materializes into the runtime call.
"""

import builtins
import os
import time
from contextlib import contextmanager

from triton import knobs
from triton.runtime.autotuner import Autotuner, Config

from .pim_config import expand_with_active_dpus


def _pim_cpu_do_bench(kernel_call, quantiles):
    """CPU-compatible replacement for Triton's default do_bench.

    Triton's built-in do_bench uses CUDA timing events and calls
    driver.get_device_interface(), which CPUDriver does not implement.
    This version uses time.perf_counter() and returns the same
    (median, p20, p80) tuple that Autotuner._bench() expects.
    """
    warmup = 1
    repeat = 3
    for _ in range(warmup):
        kernel_call()
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        kernel_call()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    n = len(times)
    p20 = times[max(0, int(n * 0.2))]
    p50 = times[n // 2]
    p80 = times[min(n - 1, int(n * 0.8))]
    return [p50, p20, p80]


class PIMNativeAutotuner(Autotuner):
    """
    Drop-in replacement for triton.Autotuner with PIM awareness.

    Inherits all behaviour from Autotuner; the only overrides are:

      __init__  — adds ACTIVE_DPUS to every config that lacks it, and
                  enables cache_results so results survive across processes.
      _bench()  — sets TRITON_PIM_ACTIVE_DPUS in the environment before
                  calling the parent's _bench(), then clears it afterwards.
                  This lets _launch_pim() pick up the correct DPU count
                  without running a separate sweep.
    """

    def __init__(self, fn, arg_names, configs, key,
                 reset_to_zero=None, restore_value=None, **kwargs):
        # configs may be either:
        #   - a static list[triton.Config]
        #   - a callable(args_dict) -> list[triton.Config]
        # The callable form lets us build a shape-aware config space from the
        # current M/N/K values at run time while preserving Triton's normal
        # autotune semantics.
        self._configs_source = configs

        # Force disk caching so the best config survives process restarts,
        # matching the behaviour of inductor's CachingAutotuner.
        kwargs["cache_results"] = True

        # Triton's default do_bench calls driver.get_device_interface() which
        # CPUDriver does not implement.  Inject a CPU-compatible timer unless
        # the caller already provided one.
        if not kwargs.get("do_bench"):
            kwargs["do_bench"] = _pim_cpu_do_bench

        if callable(configs):
            initial_configs = [Config({})]
        else:
            # Expand configs: add ACTIVE_DPUS variants for any config that
            # does not already declare it.
            initial_configs = expand_with_active_dpus(configs)

        super().__init__(
            fn, arg_names, initial_configs, key,
            reset_to_zero=reset_to_zero,
            restore_value=restore_value,
            **kwargs,
        )

    def _resolve_configs(self, args, kwargs):
        if not callable(self._configs_source):
            return expand_with_active_dpus(self._configs_source)

        argmap = {**dict(zip(self.arg_names, args)), **kwargs}
        resolved = self._configs_source(argmap)
        if not resolved:
            raise ValueError("PIM autotune config factory returned no configs")
        return expand_with_active_dpus(resolved)

    @contextmanager
    def _active_dpus_env(self, active_dpus):
        prev = os.environ.get("TRITON_PIM_ACTIVE_DPUS")
        if active_dpus is not None:
            os.environ["TRITON_PIM_ACTIVE_DPUS"] = str(active_dpus)
        try:
            yield
        finally:
            if active_dpus is None:
                return
            if prev is None:
                os.environ.pop("TRITON_PIM_ACTIVE_DPUS", None)
            else:
                os.environ["TRITON_PIM_ACTIVE_DPUS"] = prev

    def _bench(self, *args, config, **meta):
        """
        Wrap the parent's _bench() to inject ACTIVE_DPUS for the PIM driver.

        Flow:
          _bench()
            └─ os.environ["TRITON_PIM_ACTIVE_DPUS"] = str(active_dpus)
            └─ super()._bench()          (parent times the call)
                 └─ kernel_call()
                      └─ self.fn.run()
                           └─ _launch_pim()  reads TRITON_PIM_ACTIVE_DPUS
                                             skips internal sweep
        """
        active_dpus = config.kwargs.get("ACTIVE_DPUS")
        with self._active_dpus_env(active_dpus):
            return super()._bench(*args, config=config, **meta)

    def run(self, *args, **kwargs):
        old_configs = self.configs
        self.configs = self._resolve_configs(args, kwargs)
        try:
            self.nargs = dict(zip(self.arg_names, args))
            used_cached_result = True
            key = None
            if len(self.configs) > 1:
                all_args = {**self.nargs, **kwargs}
                _args = {k: v for (k, v) in all_args.items() if k in self.arg_names}
                key = [_args[key] for key in self.keys if key in _args]
                for _, arg in _args.items():
                    if hasattr(arg, "dtype"):
                        key.append(str(arg.dtype))
                key = tuple(key)
                if key not in self.cache:
                    used_cached_result = False
                    pruned_configs = self.prune_configs(kwargs)

                    def benchmark():
                        bench_start = time.time()
                        timings = {config: self._bench(*args, config=config, **kwargs) for config in pruned_configs}
                        bench_end = time.time()
                        self.bench_time = bench_end - bench_start
                        self.cache[key] = builtins.min(timings, key=timings.get)
                        full_nargs = {**self.nargs, **kwargs, **self.cache[key].all_kwargs()}
                        self.pre_hook(full_nargs, reset_only=True)
                        self.configs_timings = timings

                    if self.cache_results:
                        used_cached_result = self.check_disk_cache(key, pruned_configs, benchmark)
                    else:
                        benchmark()

                config = self.cache[key]
            else:
                config = self.configs[0]
            self.best_config = config
            if knobs.autotuning.print and not used_cached_result:
                print(f"Triton autotuning for function {self.base_fn.__name__},\nwith key as {key},\n"
                      f"finished after {self.bench_time:.2f}s,\nbest config selected: {self.best_config};")
            if config.pre_hook is not None:
                full_nargs = {**self.nargs, **kwargs, **config.all_kwargs()}
                config.pre_hook(full_nargs)
            active_dpus = config.kwargs.get("ACTIVE_DPUS")
            with self._active_dpus_env(active_dpus):
                ret = self.fn.run(
                    *args,
                    **kwargs,
                    **config.all_kwargs(),
                )
            return ret
        finally:
            self.nargs = None
            self.configs = old_configs

    def warmup(self, *args, **kwargs):
        old_configs = self.configs
        self.configs = self._resolve_configs(args, kwargs)
        try:
            self.nargs = dict(zip(self.arg_names, args))
            ret = []
            for autotune_config in self.prune_configs(kwargs):
                active_dpus = autotune_config.kwargs.get("ACTIVE_DPUS")
                with self._active_dpus_env(active_dpus):
                    ret.append(self.fn.warmup(
                        *args,
                        **kwargs,
                        **autotune_config.all_kwargs(),
                    ))
            return ret
        finally:
            self.nargs = None
            self.configs = old_configs


# ---------------------------------------------------------------------------
# Patch factory — replaces triton.autotune when triton_shared is active
# ---------------------------------------------------------------------------

def _make_pim_autotune_decorator():
    """
    Return a drop-in replacement for triton.autotune that creates
    PIMNativeAutotuner instances when TRITON_USE_PIM is enabled.
    Falls back to the original triton.autotune otherwise.
    """
    import triton
    _orig = triton.autotune

    def pim_autotune(configs, key, reset_to_zero=None, restore_value=None,
                     pre_hook=None, post_hook=None, prune_configs_by=None,
                     warmup=None, rep=None, use_cuda_graph=False,
                     do_bench=None, cache_results=False):
        if os.environ.get("TRITON_USE_PIM", "").lower() in ("1", "true", "on", "yes", "y"):
            def decorator(fn):
                return PIMNativeAutotuner(
                    fn, fn.arg_names, configs, key,
                    reset_to_zero=reset_to_zero,
                    restore_value=restore_value,
                    pre_hook=pre_hook,
                    post_hook=post_hook,
                    prune_configs_by=prune_configs_by,
                    warmup=warmup,
                    rep=rep,
                    use_cuda_graph=use_cuda_graph,
                    do_bench=do_bench,
                )
            return decorator
        return _orig(configs, key,
                     reset_to_zero=reset_to_zero,
                     restore_value=restore_value,
                     pre_hook=pre_hook, post_hook=post_hook,
                     prune_configs_by=prune_configs_by,
                     warmup=warmup, rep=rep,
                     use_cuda_graph=use_cuda_graph,
                     do_bench=do_bench,
                     cache_results=cache_results)

    return pim_autotune


def patch_triton_autotune():
    """
    Replace triton.autotune with the PIM-aware version.
    Called once when the triton_shared driver is loaded.
    Idempotent — safe to call multiple times.
    """
    import triton
    if getattr(triton.autotune, "_pim_patched", False):
        return
    patched = _make_pim_autotune_decorator()
    patched._pim_patched = True
    triton.autotune = patched
