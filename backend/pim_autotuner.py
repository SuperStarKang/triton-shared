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
from typing import Any, Dict, Optional, Tuple

from triton import knobs
from triton.runtime.autotuner import Autotuner, Config

from .pim_config import (
    expand_with_active_dpus,
    get_pim_llm_planner_configs,
    get_pim_mm_fallback_configs,
)
from .pim_autotune import get_best_config_lut, record_measured_configs
from .pim_llm_planner import planner_enabled
from .pim_plan_cache import load_best_config, store_best_config


def _maybe_write_llm_feedback(shape, best_config, timings, rounds=None):
    try:
        from .pim_llm_planner import consume_planner_event, write_feedback_jsonl
    except ImportError:
        from pim_llm_planner import consume_planner_event, write_feedback_jsonl  # type: ignore[no-redef]

    if not shape:
        return
    event = consume_planner_event(shape)
    write_feedback_jsonl(event, best_config, timings, rounds=rounds)


def _maybe_write_cache_hit_feedback(shape, best_config):
    try:
        from .pim_llm_planner import write_cache_hit_feedback_jsonl
    except ImportError:
        from pim_llm_planner import write_cache_hit_feedback_jsonl  # type: ignore[no-redef]

    write_cache_hit_feedback_jsonl(shape, best_config)


def _supplement_configs(configs, round_feedback, ndpu, max_configs, allow_best_repeat=False):
    try:
        from .pim_llm_planner import supplement_with_neighbor_configs
    except ImportError:
        from pim_llm_planner import supplement_with_neighbor_configs  # type: ignore[no-redef]

    return supplement_with_neighbor_configs(
        configs,
        round_feedback,
        ndpu,
        max_configs,
        allow_best_repeat=allow_best_repeat,
    )


def _ndpu_budget() -> int:
    env = os.getenv("TRITON_PIM_NDPU", "")
    try:
        return max(1, int(env)) if env else 2560
    except ValueError:
        return 2560


def _target_metric() -> str:
    try:
        from .pim_llm_planner import target_metric
    except ImportError:
        try:
            from pim_llm_planner import target_metric  # type: ignore[no-redef]
        except ImportError:
            return os.getenv("TRITON_PIM_LLM_TARGET_METRIC", "latency_ms")
    return target_metric()


def _llm_rounds() -> int:
    raw = os.getenv("TRITON_PIM_LLM_ROUNDS", "3")
    try:
        return max(1, int(raw))
    except ValueError:
        return 3


def _llm_topk() -> int:
    raw = os.getenv("TRITON_PIM_LLM_TOPK", "8")
    try:
        return max(1, int(raw))
    except ValueError:
        return 8


def _truthy_env(name: str) -> bool:
    return os.getenv(name, "").lower() in ("1", "true", "on", "yes", "y")


def _vendor_backend_enabled() -> bool:
    return _truthy_env("TRITON_PIM_VENDOR_BACKEND")


def _lut_cache_hit_enabled() -> bool:
    return os.getenv("TRITON_PIM_LUT_CACHE_HIT", "1").lower() not in ("0", "false", "off", "no", "n")


def _timing_value(timing):
    if isinstance(timing, (list, tuple)):
        return float(timing[0]) if timing else float("inf")
    if timing is None:
        return float("inf")
    return float(timing)


def _config_kwargs(config):
    if config is None:
        return None
    return dict(getattr(config, "kwargs", {}))


def _config_signature(config):
    kwargs = _config_kwargs(config) or {}
    try:
        return (
            int(kwargs["BLOCK_M"]),
            int(kwargs["BLOCK_N"]),
            int(kwargs["BLOCK_K"]),
            int(kwargs["ACTIVE_DPUS"]),
        )
    except (KeyError, TypeError, ValueError):
        return tuple(sorted(kwargs.items()))


def _config_from_lut_best(lut_best):
    if not lut_best:
        return None
    try:
        bm = int(lut_best.get("bm", lut_best.get("BLOCK_M")))
        bn = int(lut_best.get("bn", lut_best.get("BLOCK_N")))
        bk = int(lut_best.get("bk", lut_best.get("BLOCK_K")))
        active_dpus = int(lut_best.get("active_dpus", lut_best.get("ACTIVE_DPUS")))
    except (AttributeError, TypeError, ValueError):
        return None
    return Config({
        "BLOCK_M": bm,
        "BLOCK_N": bn,
        "BLOCK_K": bk,
        "ACTIVE_DPUS": active_dpus,
    }, num_warps=4)


def _lut_cache_round(lut_best, config):
    return [{
        "round_index": 0,
        "total_rounds": 0,
        "source": "lut_cache_hit",
        "selected_candidate_ids": [],
        "valid_candidate_ids": [],
        "invalid_candidate_ids": [],
        "fallback_reason": None,
        "planner_latency_ms": 0.0,
        "planner_reason": "LUT best used as cache seed before LLM/autotune",
        "best_config": _config_kwargs(config),
        "best_timing_ms": lut_best.get("total_ms") if isinstance(lut_best, dict) else None,
        "timings_ms": [],
    }]


def _merge_baseline_configs(configs, baselines, max_configs):
    merged = []
    seen = set()
    for config in list(baselines) + list(configs):
        if config is None:
            continue
        sig = _config_signature(config)
        if sig in seen:
            continue
        seen.add(sig)
        merged.append(config)
        if len(merged) >= max_configs:
            break
    return merged


def _tensor_dtype_name(value: Any, default: str) -> str:
    dtype = getattr(value, "dtype", None)
    if dtype is None:
        return default
    text = str(dtype)
    if text.startswith("torch."):
        text = text[len("torch."):]
    return text


def _first_present(mapping: Dict[str, Any], names) -> Any:
    for name in names:
        if name in mapping:
            return mapping[name]
    return None


def _round_timings(timings):
    if not timings:
        return []
    records = []
    for config, timing in timings.items():
        if isinstance(timing, (list, tuple)):
            timing_ms = {
                "p50": timing[0] if len(timing) > 0 else None,
                "p20": timing[1] if len(timing) > 1 else None,
                "p80": timing[2] if len(timing) > 2 else None,
            }
        else:
            timing_ms = {"value": timing}
        records.append({
            "config": _config_kwargs(config),
            "timing_ms": timing_ms,
        })
    return records


def _round_record(event, best_config, timings):
    best_timing = _timing_value(timings.get(best_config)) if timings and best_config is not None else None
    return {
        "round_index": event.round_index,
        "total_rounds": event.total_rounds,
        "selected_candidate_ids": event.selected_candidate_ids,
        "valid_candidate_ids": event.valid_candidate_ids,
        "invalid_candidate_ids": event.invalid_candidate_ids,
        "fallback_reason": event.fallback_reason,
        "planner_latency_ms": event.planner_latency_ms,
        "planner_reason": event.planner_reason,
        "best_config": _config_kwargs(best_config),
        "best_timing_ms": best_timing,
        "timings_ms": _round_timings(timings),
    }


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

    def _measure_configs(self, configs, args, kwargs):
        self.configs = expand_with_active_dpus(configs)
        pruned_configs = self.prune_configs(kwargs)
        feedback_shape = self._shape_from_args(args, kwargs)
        bench_start = time.time()
        timings = self._benchmark_pruned_configs(pruned_configs, args, kwargs, feedback_shape)
        bench_end = time.time()
        self.bench_time = bench_end - bench_start
        best_config = builtins.min(timings, key=timings.get)
        full_nargs = {**self.nargs, **kwargs, **best_config.all_kwargs()}
        self.pre_hook(full_nargs, reset_only=True)
        self.configs_timings = timings
        return best_config, timings

    def _shape_from_args(self, args, kwargs):
        all_args = {**dict(zip(self.arg_names, args)), **kwargs}
        if all(name in all_args for name in ("M", "N", "K")):
            return {
                "M": int(all_args["M"]),
                "N": int(all_args["N"]),
                "K": int(all_args["K"]),
            }
        return None

    def _vendor_backend_context(self, args, kwargs, shape) -> Optional[Tuple[Any, Dict[str, Any], Dict[str, str], Dict[str, str]]]:
        if not _vendor_backend_enabled() or shape is None:
            return None
        try:
            from .pim_backend import DEFAULT_LAYOUT, PIMBackend
        except ImportError:
            try:
                from pim_backend import DEFAULT_LAYOUT, PIMBackend  # type: ignore[no-redef]
            except ImportError:
                return None

        all_args = {**dict(zip(self.arg_names, args)), **kwargs}
        a = _first_present(all_args, ("a_ptr", "A", "a"))
        b = _first_present(all_args, ("b_ptr", "B", "b"))
        c = _first_present(all_args, ("c_ptr", "C", "c"))
        if a is None or b is None or c is None:
            return None
        dtype = {
            "A": _tensor_dtype_name(a, "int8"),
            "B": _tensor_dtype_name(b, "int8"),
            "C": _tensor_dtype_name(c, "int32"),
        }
        try:
            backend = PIMBackend()
        except Exception as exc:
            if _truthy_env("TRITON_PIM_VENDOR_BACKEND_VERBOSE"):
                print(f"[PIM vendor backend] unavailable: {exc}", flush=True)
            return None
        return backend, {"A": a, "B": b, "C": c}, dtype, DEFAULT_LAYOUT

    def _benchmark_with_vendor_backend(self, pruned_configs, args, kwargs, shape):
        context = self._vendor_backend_context(args, kwargs, shape)
        if context is None:
            return None
        backend, buffers, dtype, layout = context
        try:
            plans = backend.plans_from_triton_configs("matmul", shape, list(pruned_configs), dtype=dtype, layout=layout)
            best_plan, measurements = backend.benchmark_plans(
                "matmul",
                shape,
                plans,
                buffers,
                dtype=dtype,
                layout=layout,
                target_metric=_target_metric(),
            )
        except Exception as exc:
            if _truthy_env("TRITON_PIM_VENDOR_BACKEND_VERBOSE"):
                print(f"[PIM vendor backend] benchmark fallback: {exc}", flush=True)
            return None

        timings = {}
        best_kwargs = best_plan.to_triton_kwargs()
        for config, plan in zip(pruned_configs, plans):
            record = measurements.get(plan.candidate_id(), {})
            stats = record.get("stats", {})
            p50_ms = float(stats.get("p50_ms", stats.get("total_ms", float("inf"))))
            p20_ms = float(stats.get("p20_ms", p50_ms))
            p80_ms = float(stats.get("p80_ms", p50_ms))
            timings[config] = [p50_ms, p20_ms, p80_ms]
            if dict(config.kwargs) == best_kwargs:
                timings[config] = [p50_ms, p20_ms, p80_ms]
        print(
            f"[PIM vendor backend] measured {len(timings)} configs via "
            f"{backend.package.vendor} adapter for M={shape['M']} N={shape['N']} K={shape['K']}",
            flush=True,
        )
        return timings

    def _benchmark_pruned_configs(self, pruned_configs, args, kwargs, shape):
        vendor_timings = self._benchmark_with_vendor_backend(pruned_configs, args, kwargs, shape)
        if vendor_timings is not None:
            return vendor_timings
        return {config: self._bench(*args, config=config, **kwargs) for config in pruned_configs}

    def _record_online_lut(self, shape, timings):
        if shape is None or not timings:
            return
        record_measured_configs(shape["M"], shape["N"], shape["K"], timings)

    def _run_llm_rounds(self, args, kwargs, shape, ndpu, total_rounds):
        best_config = None
        best_timing = None
        all_rounds = []
        round_feedback = []
        lut_best = get_best_config_lut(shape["M"], shape["N"], shape["K"], ndpu)
        lut_best_config = _config_from_lut_best(lut_best)

        for round_index in range(1, total_rounds + 1):
            planner_result = get_pim_llm_planner_configs(
                shape["M"],
                shape["N"],
                shape["K"],
                ndpu,
                lut_best=lut_best,
                round_index=round_index,
                total_rounds=total_rounds,
                round_feedback=round_feedback,
            )
            event = planner_result.event
            if planner_result.used_fallback or not planner_result.configs:
                all_rounds.append(_round_record(event, None, None))
                if best_config is not None:
                    break
                fallback_configs = get_pim_mm_fallback_configs(
                    shape["M"], shape["N"], shape["K"], ndpu, lut_best=lut_best
                )
                return None, fallback_configs, all_rounds

            configs = _supplement_configs(
                planner_result.configs,
                round_feedback,
                ndpu,
                _llm_topk(),
                allow_best_repeat=(round_index == total_rounds),
            )
            configs = _merge_baseline_configs(
                configs,
                [lut_best_config, best_config],
                _llm_topk(),
            )

            print(
                f"[PIM LLM planner] round {round_index}/{total_rounds}: "
                f"using {len(configs)} generated/neighbor configs "
                f"for M={shape['M']} N={shape['N']} K={shape['K']} "
                f"({event.planner_latency_ms:.1f} ms)",
                flush=True,
            )
            round_best, timings = self._measure_configs(configs, args, kwargs)
            self._record_online_lut(shape, timings)
            round_best_timing = _timing_value(timings.get(round_best))
            record = _round_record(event, round_best, timings)
            all_rounds.append(record)
            round_feedback.append(record)

            if best_config is None or round_best_timing < best_timing:
                best_config = round_best
                best_timing = round_best_timing

        return best_config, None, all_rounds

    def _run_with_config(self, config, args, kwargs):
        if config.pre_hook is not None:
            full_nargs = {**self.nargs, **kwargs, **config.all_kwargs()}
            config.pre_hook(full_nargs)
        active_dpus = config.kwargs.get("ACTIVE_DPUS")
        with self._active_dpus_env(active_dpus):
            return self.fn.run(
                *args,
                **kwargs,
                **config.all_kwargs(),
            )

    def _build_run_context(self, args, kwargs):
        self.nargs = dict(zip(self.arg_names, args))
        all_args = {**self.nargs, **kwargs}
        kernel_args = {k: v for (k, v) in all_args.items() if k in self.arg_names}
        key = [kernel_args[name] for name in self.keys if name in kernel_args]
        for _, arg in kernel_args.items():
            if hasattr(arg, "dtype"):
                key.append(str(arg.dtype))
        tuning_key = tuple(key)
        shape = None
        if all(name in all_args for name in ("M", "N", "K")):
            shape = {
                "M": int(all_args["M"]),
                "N": int(all_args["N"]),
                "K": int(all_args["K"]),
            }
        return tuning_key, shape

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
        try:
            key, feedback_shape = self._build_run_context(args, kwargs)

            # Cache hit must happen before shape-aware config resolution.  This
            # avoids calling the LLM planner when a measured best config for the
            # same problem signature is already known.
            if key in self.cache:
                config = self.cache[key]
                self.best_config = config
                _maybe_write_cache_hit_feedback(feedback_shape, config)
                return self._run_with_config(config, args, kwargs)

            if self.cache_results:
                cached_config = load_best_config(
                    self.fn,
                    key,
                    feedback_shape,
                    _ndpu_budget(),
                    _target_metric(),
                )
                if cached_config is not None:
                    self.cache[key] = cached_config
                    self.best_config = cached_config
                    _maybe_write_cache_hit_feedback(feedback_shape, cached_config)
                    return self._run_with_config(cached_config, args, kwargs)

            if _lut_cache_hit_enabled() and feedback_shape is not None:
                lut_best = get_best_config_lut(
                    feedback_shape["M"],
                    feedback_shape["N"],
                    feedback_shape["K"],
                    _ndpu_budget(),
                )
                lut_config = _config_from_lut_best(lut_best)
                if lut_config is not None:
                    self.cache[key] = lut_config
                    self.best_config = lut_config
                    rounds = _lut_cache_round(lut_best, lut_config)
                    if self.cache_results:
                        store_best_config(
                            self.fn,
                            key,
                            feedback_shape,
                            _ndpu_budget(),
                            _target_metric(),
                            lut_config,
                            rounds=rounds,
                        )
                    print(
                        "[PIM autotune] using LUT best as cache seed; "
                        "set TRITON_PIM_LUT_CACHE_HIT=0 to force LLM/autotune",
                        flush=True,
                    )
                    _maybe_write_cache_hit_feedback(feedback_shape, lut_config)
                    return self._run_with_config(lut_config, args, kwargs)

            rounds = []
            if planner_enabled() and feedback_shape is not None and _llm_rounds() >= 1:
                round_best, fallback_configs, rounds = self._run_llm_rounds(
                    args, kwargs, feedback_shape, _ndpu_budget(), _llm_rounds()
                )
                if round_best is not None:
                    self.cache[key] = round_best
                    self.best_config = round_best
                    if self.cache_results:
                        store_best_config(
                            self.fn,
                            key,
                            feedback_shape,
                            _ndpu_budget(),
                            _target_metric(),
                            round_best,
                            rounds=rounds,
                        )
                    ret = self._run_with_config(round_best, args, kwargs)
                    _maybe_write_llm_feedback(feedback_shape, round_best, None, rounds=rounds)
                    return ret
                if fallback_configs is not None:
                    self.configs = fallback_configs
                else:
                    self.configs = self._resolve_configs(args, kwargs)
            else:
                self.configs = self._resolve_configs(args, kwargs)

            used_cached_result = True
            timings_for_feedback = None
            if len(self.configs) > 1:
                if key not in self.cache:
                    used_cached_result = False
                    pruned_configs = self.prune_configs(kwargs)

                    def benchmark():
                        bench_start = time.time()
                        timings = self._benchmark_pruned_configs(pruned_configs, args, kwargs, feedback_shape)
                        bench_end = time.time()
                        self.bench_time = bench_end - bench_start
                        self.cache[key] = builtins.min(timings, key=timings.get)
                        full_nargs = {**self.nargs, **kwargs, **self.cache[key].all_kwargs()}
                        self.pre_hook(full_nargs, reset_only=True)
                        self.configs_timings = timings
                        nonlocal_timings[0] = timings

                    nonlocal_timings = [None]

                    if self.cache_results:
                        used_cached_result = self.check_disk_cache(key, pruned_configs, benchmark)
                    else:
                        benchmark()
                    timings_for_feedback = nonlocal_timings[0]
                    self._record_online_lut(feedback_shape, timings_for_feedback)

                config = self.cache[key]
            else:
                config = self.configs[0]
            self.best_config = config
            if self.cache_results:
                store_best_config(
                    self.fn,
                    key,
                    feedback_shape,
                    _ndpu_budget(),
                    _target_metric(),
                    config,
                    rounds=rounds,
                )
            if knobs.autotuning.print and not used_cached_result:
                print(f"Triton autotuning for function {self.base_fn.__name__},\nwith key as {key},\n"
                      f"finished after {self.bench_time:.2f}s,\nbest config selected: {self.best_config};")
            ret = self._run_with_config(config, args, kwargs)
            _maybe_write_llm_feedback(feedback_shape, config, timings_for_feedback, rounds=rounds)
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
