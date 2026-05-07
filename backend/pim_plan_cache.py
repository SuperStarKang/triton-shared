"""Per-shape PIM autotune cache helpers.

The canonical PIM autotune cache is the same per-shape JSON file used as LLM
feedback memory:

    $TRITON_CACHE_DIR/pim_autotune/M{M}_N{N}_K{K}.json

This keeps cache hit, measured history, bad-pattern analysis, and LLM feedback
in one source of truth instead of splitting them across multiple cache files.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from triton._C.libtriton import get_cache_invalidating_env_vars
from triton.runtime.autotuner import Config
from triton.runtime.cache import triton_key
from triton.runtime.driver import driver
from triton.runtime.jit import JITFunction


_CACHE_VERSION = 1


def load_best_config(
    fn: Any,
    tuning_key: Tuple[Any, ...],
    shape: Optional[Dict[str, int]],
    ndpu: int,
    target_metric: str,
) -> Optional[Config]:
    """Return a cached best config for the current problem, if one exists."""
    if not tuning_key or shape is None:
        return None
    path = _cache_file(shape)
    if not path.exists():
        return None
    try:
        with open(path) as f:
            payload = json.load(f)
        if payload.get("cache_signature") != _cache_signature(fn, tuning_key, shape, ndpu, target_metric):
            return None
        best_config = payload.get("best_config")
        if not isinstance(best_config, dict):
            return None
        return _config_from_payload(best_config)
    except Exception:
        return None


def store_best_config(
    fn: Any,
    tuning_key: Tuple[Any, ...],
    shape: Optional[Dict[str, int]],
    ndpu: int,
    target_metric: str,
    best_config: Config,
    rounds: Optional[list] = None,
) -> None:
    """Persist the measured best config for future cache-first launches."""
    if not tuning_key or shape is None:
        return
    if best_config.pre_hook:
        return
    path = _cache_file(shape)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _load_payload(path)
    best_payload = _config_payload(best_config)
    p50_ms = _best_timing_from_rounds(rounds, best_config)
    if p50_ms is not None:
        best_payload["p50_ms"] = p50_ms
    payload.update({
        "schema_version": 2,
        "cache_version": _CACHE_VERSION,
        "shape": shape,
        "cache_signature": _cache_signature(fn, tuning_key, shape, ndpu, target_metric),
        "tuning_key": _jsonable_tuple(tuning_key),
        "ndpu": ndpu,
        "target_metric": target_metric,
        "best_config": best_payload,
        "rounds": rounds or payload.get("rounds", []),
    })
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def _cache_signature(
    fn: Any,
    tuning_key: Tuple[Any, ...],
    shape: Optional[Dict[str, int]],
    ndpu: int,
    target_metric: str,
) -> Dict[str, Any]:
    jit_fn = _unwrap_jit(fn)
    return {
        "cache_version": _CACHE_VERSION,
        "triton_key": triton_key(),
        "target": str(driver.active.get_current_target()),
        "fn_cache_key": getattr(jit_fn, "cache_key", ""),
        "env_vars": sorted(get_cache_invalidating_env_vars().items()),
        "tuning_key": _jsonable_tuple(tuning_key),
        "shape": shape,
        "ndpu": ndpu,
        "target_metric": target_metric,
        "binary_signature": _binary_signature(),
        "planner_signature": _planner_signature(),
    }


def _unwrap_jit(fn: Any) -> JITFunction:
    while not isinstance(fn, JITFunction):
        fn = fn.fn
    return fn


def _jsonable_tuple(values) -> list:
    result = []
    for value in values:
        try:
            json.dumps(value)
            result.append(value)
        except TypeError:
            result.append(str(value))
    return result


def _config_payload(config: Config) -> Dict[str, Any]:
    kwargs = dict(config.kwargs)
    return {
        **kwargs,
        "kwargs": kwargs,
        "num_warps": config.num_warps,
        "num_ctas": config.num_ctas,
        "num_stages": config.num_stages,
        "maxnreg": config.maxnreg,
        "ir_override": config.ir_override,
    }


def _config_from_payload(payload: Dict[str, Any]) -> Config:
    kwargs = payload.get("kwargs")
    if not isinstance(kwargs, dict):
        kwargs = {
            key: payload[key]
            for key in ("BLOCK_M", "BLOCK_N", "BLOCK_K", "ACTIVE_DPUS")
            if key in payload
        }
    return Config(
        dict(kwargs),
        num_warps=payload.get("num_warps", 4),
        num_ctas=payload.get("num_ctas", 1),
        num_stages=payload.get("num_stages", 3),
        maxnreg=payload.get("maxnreg"),
        ir_override=payload.get("ir_override"),
    )


def _best_timing_from_rounds(rounds: Optional[list], best_config: Config):
    if not rounds:
        return None
    best_kwargs = dict(best_config.kwargs)
    best = None
    for round_item in rounds:
        for item in round_item.get("timings_ms", []) if isinstance(round_item, dict) else []:
            if item.get("config") != best_kwargs:
                continue
            timing = item.get("timing_ms", {})
            value = timing.get("p50", timing.get("value"))
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            best = value if best is None else min(best, value)
    return best


def _binary_signature() -> Dict[str, Any]:
    pgemm_root = _default_upmem_pgemm_root()
    return {
        "device_binary": _path_signature(os.getenv(
            "TRITON_PIM_DPU_BINARY",
            str(pgemm_root / "dpu" / "gemm_dpu_triton"),
        )),
        "host_library": _path_signature(os.getenv(
            "TRITON_PIM_LIB",
            str(pgemm_root / "lib" / "libPGEMM.so"),
        )),
        "lut_profile": _path_signature(str(pgemm_root / "profiling" / "profile_pim_lut.py")),
    }


def _default_upmem_pgemm_root() -> Path:
    return Path(__file__).resolve().parents[1] / "vendors" / "upmem" / "pgemm"


def _cache_file(shape: Dict[str, int]) -> Path:
    base = os.getenv("TRITON_CACHE_DIR", str(Path.home() / ".triton" / "cache"))
    return Path(base) / "pim_autotune" / f"M{shape['M']}_N{shape['N']}_K{shape['K']}.json"


def _load_payload(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with open(path) as f:
            payload = json.load(f)
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _planner_signature() -> Dict[str, Any]:
    triton_shared_root = Path(__file__).resolve().parents[1]
    default_script = triton_shared_root / "tools" / "pim_llm_planner" / "openai_pim_planner.py"
    vendor_root = os.getenv("TRITON_PIM_VENDOR_ROOT", "")
    return {
        "enabled": os.getenv("TRITON_PIM_LLM_PLANNER", ""),
        "cmd": os.getenv("TRITON_PIM_LLM_PLANNER_CMD", ""),
        "model": os.getenv("TRITON_PIM_LLM_OPENAI_MODEL", "gpt-5-mini"),
        "rounds": os.getenv("TRITON_PIM_LLM_ROUNDS", "3"),
        "topk": os.getenv("TRITON_PIM_LLM_TOPK", "8"),
        "target_metric": os.getenv("TRITON_PIM_LLM_TARGET_METRIC", "latency_ms"),
        "lut_cache_hit": os.getenv("TRITON_PIM_LUT_CACHE_HIT", "1"),
        "vendor_backend": os.getenv("TRITON_PIM_VENDOR_BACKEND", ""),
        "vendor_backend_verbose": os.getenv("TRITON_PIM_VENDOR_BACKEND_VERBOSE", ""),
        "vendor_bench_warmup": os.getenv("TRITON_PIM_VENDOR_BENCH_WARMUP", ""),
        "vendor_bench_repeat": os.getenv("TRITON_PIM_VENDOR_BENCH_REPEAT", ""),
        "vendor_root": vendor_root,
        "vendor_package": os.getenv("TRITON_PIM_VENDOR_PACKAGE", ""),
        "vendor_adapter": _path_signature(str(Path(vendor_root) / "adapter" / "libupmem_pim_adapter.so"))
        if vendor_root else {},
        "default_script": _path_signature(str(default_script)),
    }


def _path_signature(path: str) -> Dict[str, Any]:
    p = Path(path)
    try:
        stat = p.stat()
        return {
            "path": str(p),
            "exists": True,
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    except OSError:
        return {
            "path": str(p),
            "exists": False,
            "size_bytes": 0,
            "mtime_ns": 0,
        }
