"""External JSON planner for LLM-generated PIM tiling candidates.

The planner is intentionally advisory: it proposes concrete tiling candidates
from hardware/binary context, and PIMNativeAutotuner still measures validated
configs to choose the final best plan.
"""

from __future__ import annotations

import json
import hashlib
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

import triton

try:
    from .pim_hardware_spec import UPMEM_PIM
except ImportError:
    from pim_hardware_spec import UPMEM_PIM  # type: ignore[no-redef]

try:
    from .pim_backend import DEFAULT_DTYPE, DEFAULT_LAYOUT, PIMBackend
except ImportError:
    try:
        from pim_backend import DEFAULT_DTYPE, DEFAULT_LAYOUT, PIMBackend  # type: ignore[no-redef]
    except ImportError:
        PIMBackend = None  # type: ignore[assignment]
        DEFAULT_DTYPE = {"A": "int8", "B": "int8", "C": "int32"}  # type: ignore[assignment]
        DEFAULT_LAYOUT = {"A": "row_major", "B": "row_major", "C": "row_major"}  # type: ignore[assignment]


_TRUTHY = {"1", "true", "on", "yes", "y"}
_DEFAULT_TARGET_METRIC = "latency_ms"
_DEFAULT_TIMEOUT_MS = 5000
_DEFAULT_TOPK = 8
_TRITON_SHARED_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_TOOL_DIR = _TRITON_SHARED_ROOT / "tools" / "pim_llm_planner"
_DEFAULT_PLANNER_SCRIPT = _DEFAULT_TOOL_DIR / "openai_pim_planner.py"
_DEFAULT_FEEDBACK_PATH = _DEFAULT_TOOL_DIR / "pim_llm_feedback.jsonl"

_LATEST_EVENTS: Dict[Tuple[int, int, int], "PlannerEvent"] = {}
_PLANNER_RESULTS: Dict[Tuple[Any, ...], "PlannerResult"] = {}
_BACKEND_CONTEXT: Optional[Dict[str, Any]] = None


@dataclass
class PlannerEvent:
    shape: Dict[str, int]
    target_metric: str = _DEFAULT_TARGET_METRIC
    selected_candidate_ids: List[str] = field(default_factory=list)
    valid_candidate_ids: List[str] = field(default_factory=list)
    invalid_candidate_ids: List[str] = field(default_factory=list)
    fallback_reason: Optional[str] = None
    planner_latency_ms: Optional[float] = None
    planner_reason: Optional[str] = None
    round_index: int = 1
    total_rounds: int = 1


@dataclass
class PlannerResult:
    configs: List[Any]
    event: PlannerEvent
    used_fallback: bool = False


def planner_enabled() -> bool:
    return os.getenv("TRITON_PIM_LLM_PLANNER", "").lower() in _TRUTHY


def candidate_id(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    worker_count: int,
    tasklets_per_worker: int = 16,
    binary_id: str = "",
) -> str:
    suffix = f"_{binary_id}" if binary_id else ""
    return (
        f"tm{tile_m}_tn{tile_n}_tk{tile_k}"
        f"_workers{worker_count}_tasklets{tasklets_per_worker}{suffix}"
    )


def _read_int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, "")
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, value)


def target_metric() -> str:
    return os.getenv("TRITON_PIM_LLM_TARGET_METRIC", _DEFAULT_TARGET_METRIC)


def make_seed_candidates(
    m: int,
    n: int,
    k: int,
    ndpu: int,
    block_sizes: Iterable[Tuple[int, int, int]],
    dpu_candidates: Callable[[int, int], List[int]],
) -> List[Dict[str, Any]]:
    """Build deterministic baseline candidates for planner context only."""
    del k  # K is part of the request shape; seed enumeration uses tile_k.
    binary = _binary_request()
    binary_id = str(binary.get("binary_id", ""))
    constraints = binary.get("constraints", {}) if isinstance(binary.get("constraints"), dict) else {}
    tasklets = int(constraints.get("tasklets_per_worker_values", [16])[0]) if constraints.get("tasklets_per_worker_values") else 16
    seen: Set[str] = set()
    pool: List[Dict[str, Any]] = []
    for bm, bk, bn in block_sizes:
        total_tiles = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
        for dpus in dpu_candidates(ndpu, total_tiles):
            cid = candidate_id(bm, bn, bk, dpus, tasklets, binary_id)
            if cid in seen:
                continue
            seen.add(cid)
            pool.append({
                "id": cid,
                "tile_m": bm,
                "tile_n": bn,
                "tile_k": bk,
                "worker_count": dpus,
                "tasklets_per_worker": tasklets,
                "binary_id": binary_id,
            })
    return pool


def _path_metadata(path: str) -> Dict[str, Any]:
    if not path:
        return {"path": "", "exists": False, "size_bytes": 0}
    p = Path(path)
    try:
        size = p.stat().st_size if p.exists() else 0
    except OSError:
        size = 0
    return {
        "path": path,
        "name": p.name,
        "exists": p.exists(),
        "size_bytes": size,
    }


def _default_upmem_pgemm_root() -> Path:
    return Path(__file__).resolve().parents[1] / "vendors" / "upmem" / "pgemm"


def _hardware_request(ndpu: int) -> Dict[str, Any]:
    backend_context = _backend_planner_context()
    if backend_context is not None:
        hardware = dict(backend_context["hardware"])
        hardware["max_workers"] = min(int(hardware.get("max_workers", ndpu)), ndpu)
        return hardware
    return {
        "vendor": "UPMEM",
        "max_workers": ndpu,
        "max_tasklets_per_worker": UPMEM_PIM.max_tasklets,
        "default_tasklets_per_worker": UPMEM_PIM.default_tasklets,
        "worker_local_memory_bytes": UPMEM_PIM.wram_size_kb * 1024,
        "alignment_bytes": UPMEM_PIM.transfer_align_bytes,
    }


def _binary_request() -> Dict[str, Any]:
    backend_context = _backend_planner_context()
    if backend_context is not None:
        return backend_context["binary"]
    pgemm_root = _default_upmem_pgemm_root()
    dpu_binary = os.getenv(
        "TRITON_PIM_DPU_BINARY",
        str(pgemm_root / "dpu" / "gemm_dpu_triton"),
    )
    host_library = os.getenv(
        "TRITON_PIM_LIB",
        str(pgemm_root / "lib" / "libPGEMM.so"),
    )
    return {
        "vendor": "UPMEM",
        "op": "matmul",
        "device_binary": _path_metadata(dpu_binary),
        "host_library": _path_metadata(host_library),
        "supported_dtype": {"A": "int8", "B": "int8", "C": "int32"},
        "compile_time_tasklets": UPMEM_PIM.default_tasklets,
    }


def _binaries_request() -> List[Dict[str, Any]]:
    backend_context = _backend_planner_context()
    if backend_context is not None and isinstance(backend_context.get("binaries"), list):
        return backend_context["binaries"]
    return [_binary_request()]


def _vendor_request() -> Optional[Dict[str, Any]]:
    backend_context = _backend_planner_context()
    if backend_context is not None:
        return backend_context["vendor"]
    return None


def _backend_planner_context() -> Optional[Dict[str, Any]]:
    global _BACKEND_CONTEXT
    if _BACKEND_CONTEXT is not None:
        return _BACKEND_CONTEXT
    if PIMBackend is None:
        return None
    try:
        backend = PIMBackend()
        _BACKEND_CONTEXT = backend.planner_context("matmul", DEFAULT_DTYPE, DEFAULT_LAYOUT)
        return _BACKEND_CONTEXT
    except Exception:
        return None


def _build_request(
    m: int,
    n: int,
    k: int,
    ndpu: int,
    seed_candidates: List[Dict[str, Any]],
    lut_best: Optional[Dict[str, Any]],
    max_returned: int,
    metric: str,
    round_index: int = 1,
    total_rounds: int = 1,
    round_feedback: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    return {
        "planner_kind": "pim_tiling_topk",
        "op": "matmul",
        "target_metric": metric,
        "problem": {
            "M": m,
            "N": n,
            "K": k,
            "dtype": DEFAULT_DTYPE,
            "layout": DEFAULT_LAYOUT,
        },
        "round": {"index": round_index, "total": total_rounds},
        "vendor": _vendor_request(),
        "hardware": _hardware_request(ndpu),
        "binary": _binary_request(),
        "binaries": _binaries_request(),
        "optimization_menu": [
            "LLM generates top-k tiling candidates; autotune selects the final measured best",
            "prefer enough independent tiles to saturate the vendor worker budget",
            "avoid tile_k values likely to exceed local memory pressure",
            "respect the selected binary constraints before proposing candidates",
            "keep worker_count within the hardware and binary limits",
            "use LUT history and seed candidates as hints, not hard constraints",
        ],
        "seed_candidates": seed_candidates,
        "history": {
            "lut_best": lut_best,
            "lut_summary": _lut_summary(m, n, k, ndpu),
            "feedback_summary": _feedback_history_summary(m, n, k),
            "previous_rounds": round_feedback or [],
            "round_analysis": _round_analysis(round_feedback, ndpu),
        },
        "constraints": {
            "max_returned": max_returned,
            "required_fields": ["tile_m", "tile_n", "tile_k", "worker_count", "tasklets_per_worker", "binary_id"],
            "min_block_value": 1,
            "max_worker_count": ndpu,
        },
    }


def _lut_summary(m: int, n: int, k: int, ndpu: int, max_records: int = 16) -> Dict[str, Any]:
    path = _lut_cache_file(m, n, k)
    summary: Dict[str, Any] = {
        "source": str(path),
        "exists": path.exists(),
        "num_tile_entries": 0,
        "top_records": [],
    }
    if not path.exists():
        return summary
    try:
        with open(path) as f:
            data = json.load(f)
    except Exception as exc:
        summary["load_error"] = exc.__class__.__name__
        return summary

    records = []
    for tile_key, tile_data in data.items():
        try:
            bm, bk, bn = [int(part) for part in tile_key.split(",")]
        except (ValueError, AttributeError):
            continue
        candidates = tile_data.get("candidates", [])
        summary["num_tile_entries"] += 1
        for candidate in candidates:
            try:
                active_dpus = int(candidate["active_dpus"])
                total_ms = float(candidate["total_ms"])
            except (KeyError, TypeError, ValueError):
                continue
            if active_dpus > ndpu:
                continue
            records.append({
                "tile_m": bm,
                "tile_n": bn,
                "tile_k": bk,
                "worker_count": active_dpus,
                "latency_ms": total_ms,
                "pack_ms": candidate.get("pack_ms"),
                "h2d_ms": candidate.get("h2d_ms"),
                "compute_ms": candidate.get("compute_ms"),
                "d2h_ms": candidate.get("d2h_ms"),
                "scatter_ms": candidate.get("scatter_ms"),
                "tasks_per_worker": candidate.get("tasks_per_dpu"),
                "waves": candidate.get("waves"),
            })

    cache_analysis = data.get("analysis", {})
    if isinstance(cache_analysis, dict):
        summary["cache_analysis"] = {
            "best_records": cache_analysis.get("best_records", [])[:max_records],
            "worst_records": cache_analysis.get("worst_records", [])[:max_records],
            "bad_patterns": cache_analysis.get("bad_patterns", []),
            "do_not_repeat_candidate_ids": cache_analysis.get("do_not_repeat_candidate_ids", [])[:max_records],
        }
    records.sort(key=lambda item: item["latency_ms"])
    summary["best_records"] = records[:max_records]
    summary["worst_records"] = list(reversed(records[-max_records:])) if records else []
    summary["top_records"] = summary["best_records"]
    summary["num_total_records"] = len(records)
    return summary


def _lut_cache_file(m: int, n: int, k: int) -> Path:
    base = os.getenv("TRITON_CACHE_DIR", str(Path.home() / ".triton" / "cache"))
    return Path(base) / "pim_autotune" / f"M{m}_N{n}_K{k}.json"


def _feedback_history_summary(m: int, n: int, k: int, max_records: int = 8) -> Dict[str, Any]:
    path = _lut_cache_file(m, n, k)
    summary: Dict[str, Any] = {
        "source": str(path),
        "exists": path.exists(),
        "recent_records": [],
    }
    if not path.exists():
        return summary
    try:
        with open(path) as f:
            data = json.load(f)
    except Exception as exc:
        summary["load_error"] = exc.__class__.__name__
        return summary

    rounds = data.get("rounds", [])
    records = rounds if isinstance(rounds, list) else []
    compact = []
    for record in records[-max_records:]:
        compact.append({
            "best_config": record.get("best_config"),
            "valid_candidate_ids": record.get("valid_candidate_ids", []),
            "invalid_candidate_ids": record.get("invalid_candidate_ids", []),
            "fallback_reason": record.get("fallback_reason"),
            "planner_reason": record.get("planner_reason"),
            "round_index": record.get("round_index"),
            "best_timing_ms": record.get("best_timing_ms"),
        })
    summary["recent_records"] = compact
    summary["num_matching_records"] = len(records)
    analysis = data.get("analysis", {})
    if isinstance(analysis, dict):
        summary["bad_patterns"] = analysis.get("bad_patterns", [])
        summary["best_records"] = analysis.get("best_records", [])[:max_records]
        summary["worst_records"] = analysis.get("worst_records", [])[:max_records]
    return summary


def _compact_feedback_rounds(rounds: Any, max_rounds: int = 3) -> List[Dict[str, Any]]:
    if not isinstance(rounds, list):
        return []
    compact = []
    for item in rounds[-max_rounds:]:
        if not isinstance(item, dict):
            continue
        compact.append({
            "round_index": item.get("round_index"),
            "best_config": item.get("best_config"),
            "best_timing_ms": item.get("best_timing_ms"),
            "valid_candidate_ids": item.get("valid_candidate_ids", []),
            "invalid_candidate_ids": item.get("invalid_candidate_ids", []),
            "planner_reason": item.get("planner_reason"),
        })
    return compact


def _round_analysis(round_feedback: Optional[List[Dict[str, Any]]], ndpu: int) -> Dict[str, Any]:
    measurements = _flatten_round_measurements(round_feedback)
    measurements.sort(key=lambda item: item["p50_ms"])
    measured_ids = [item["id"] for item in measurements]
    best = measurements[0] if measurements else None
    worst = list(reversed(measurements[-min(8, len(measurements)):])) if measurements else []
    return {
        "ranked_measurements": measurements[:16],
        "best_config": best,
        "worst_configs": worst,
        "bad_patterns": _bad_patterns(measurements, ndpu),
        "do_not_repeat_candidate_ids": measured_ids,
    }


def _flatten_round_measurements(round_feedback: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    if not round_feedback:
        return []
    by_id: Dict[str, Dict[str, Any]] = {}
    for round_item in round_feedback:
        for item in round_item.get("timings_ms", []) if isinstance(round_item, dict) else []:
            config = item.get("config")
            timing = item.get("timing_ms", {})
            if not isinstance(config, dict):
                continue
            try:
                p50 = float(timing.get("p50", timing.get("value")))
            except (TypeError, ValueError):
                continue
            try:
                tile_m = int(config.get("tile_m", config.get("BLOCK_M")))
                tile_n = int(config.get("tile_n", config.get("BLOCK_N")))
                tile_k = int(config.get("tile_k", config.get("BLOCK_K")))
                worker_count = int(config.get("worker_count", config.get("ACTIVE_DPUS")))
                tasklets = int(config.get("tasklets_per_worker", config.get("TASKLETS_PER_WORKER", 16)))
                binary_id = str(config.get("binary_id", ""))
            except (TypeError, ValueError):
                continue
            cid = candidate_id(
                tile_m,
                tile_n,
                tile_k,
                worker_count,
                tasklets,
                binary_id,
            )
            record = {
                "id": cid,
                "config": {
                    "tile_m": tile_m,
                    "tile_n": tile_n,
                    "tile_k": tile_k,
                    "worker_count": worker_count,
                    "tasklets_per_worker": tasklets,
                    "binary_id": binary_id,
                },
                "p50_ms": p50,
                "p20_ms": timing.get("p20"),
                "p80_ms": timing.get("p80"),
                "round_index": round_item.get("round_index"),
            }
            prev = by_id.get(cid)
            if prev is None or p50 < prev["p50_ms"]:
                by_id[cid] = record
    return list(by_id.values())


def _bad_patterns(measurements: List[Dict[str, Any]], ndpu: int) -> List[str]:
    if len(measurements) < 2:
        return []
    sorted_measurements = sorted(measurements, key=lambda item: item["p50_ms"])
    best_ms = sorted_measurements[0]["p50_ms"]
    bad_cutoff = best_ms * 1.15
    bad = [item for item in sorted_measurements if item["p50_ms"] >= bad_cutoff]
    patterns = []

    small_bn = sorted({item["config"]["tile_n"] for item in bad if item["config"]["tile_n"] <= 16})
    if small_bn:
        patterns.append(
            f"BN={small_bn} appeared in slow candidates; avoid very small N tiles unless needed for binary limits"
        )

    high_dpu_bad = [
        item for item in bad
        if item["config"]["worker_count"] >= min(ndpu, 2048)
    ]
    if high_dpu_bad:
        patterns.append(
            f"worker_count={min(ndpu, 2048)} did not guarantee lower latency; avoid max workers unless prior rounds show benefit"
        )

    by_shape: Dict[Tuple[int, int, int], List[Dict[str, Any]]] = {}
    for item in sorted_measurements:
        cfg = item["config"]
        by_shape.setdefault((cfg["tile_m"], cfg["tile_n"], cfg["tile_k"]), []).append(item)
    for (bm, bn, bk), items in by_shape.items():
        if len(items) < 2:
            continue
        items = sorted(items, key=lambda item: item["p50_ms"])
        fastest = items[0]
        slowest = items[-1]
        if slowest["p50_ms"] >= fastest["p50_ms"] * 1.15:
            patterns.append(
                f"For tile_m={bm} tile_n={bn} tile_k={bk}, "
                f"worker_count={slowest['config']['worker_count']} was slower than "
                f"worker_count={fastest['config']['worker_count']}; prefer the faster worker range"
            )

    high_bk_bad = sorted({item["config"]["tile_k"] for item in bad if item["config"]["tile_k"] >= 256})
    if high_bk_bad:
        patterns.append(
            f"tile_k={high_bk_bad} can be slow when paired with poor tile_n/worker_count; only keep it near measured winners"
        )

    return patterns[:6]


def supplement_with_neighbor_configs(
    configs: List[Any],
    round_feedback: Optional[List[Dict[str, Any]]],
    ndpu: int,
    max_configs: int,
    allow_best_repeat: bool = False,
) -> List[Any]:
    """Fill candidate lists with deterministic neighbors around measured winners."""
    result = list(configs[:max_configs])
    seen = {_config_id_from_config(config) for config in result}
    measured = _flatten_round_measurements(round_feedback)
    measured_ids = {item["id"] for item in measured}
    if allow_best_repeat and measured:
        measured_ids.discard(min(measured, key=lambda item: item["p50_ms"])["id"])
    if len(result) >= max_configs:
        return result
    for candidate in _neighbor_candidates(measured, ndpu):
        cid = candidate["id"]
        if cid in seen or cid in measured_ids:
            continue
        seen.add(cid)
        result.append(triton.Config({
            "BLOCK_M": candidate["tile_m"],
            "BLOCK_N": candidate["tile_n"],
            "BLOCK_K": candidate["tile_k"],
            "ACTIVE_DPUS": candidate["worker_count"],
        }))
        if len(result) >= max_configs:
            break
    return result


def _neighbor_candidates(measured: List[Dict[str, Any]], ndpu: int) -> List[Dict[str, Any]]:
    binary_id = str(_binary_request().get("binary_id", ""))
    if measured:
        bases = sorted(measured, key=lambda item: item["p50_ms"])[:3]
    else:
        bases = [{
            "config": {"tile_m": 128, "tile_n": 32, "tile_k": 128, "worker_count": min(ndpu, 1024)}
        }]

    candidates = []
    seen: Set[str] = set()
    dpu_values = [value for value in (256, 512, 1024, 2048) if value <= ndpu]
    for base in bases:
        cfg = base["config"]
        for bm in _nearby_power2(cfg["tile_m"], 64, 256):
            for bn in _nearby_power2(cfg["tile_n"], 16, 64):
                for bk in _nearby_power2(cfg["tile_k"], 64, 256):
                    for dpus in dpu_values:
                        cid = candidate_id(bm, bn, bk, dpus, 16, binary_id)
                        if cid in seen:
                            continue
                        seen.add(cid)
                        candidates.append({
                            "id": cid,
                            "tile_m": bm,
                            "tile_n": bn,
                            "tile_k": bk,
                            "worker_count": dpus,
                            "tasklets_per_worker": 16,
                            "binary_id": binary_id,
                        })
    return candidates


def _nearby_power2(value: int, min_value: int, max_value: int) -> List[int]:
    values = [value // 2, value, value * 2]
    result = []
    for item in values:
        if item < min_value or item > max_value:
            continue
        if item > 0 and (item & (item - 1)) == 0 and item not in result:
            result.append(item)
    return result


def _config_id_from_config(config: Any) -> str:
    kwargs = getattr(config, "kwargs", {})
    return candidate_id(
        int(kwargs["BLOCK_M"]),
        int(kwargs["BLOCK_N"]),
        int(kwargs["BLOCK_K"]),
        int(kwargs["ACTIVE_DPUS"]),
        int(kwargs.get("TASKLETS_PER_WORKER", kwargs.get("tasklets_per_worker", 16))),
        str(kwargs.get("binary_id", "")),
    )


def _fallback_event(
    m: int,
    n: int,
    k: int,
    metric: str,
    reason: str,
    latency_ms: Optional[float] = None,
    planner_reason: Optional[str] = None,
    round_index: int = 1,
    total_rounds: int = 1,
) -> PlannerEvent:
    return PlannerEvent(
        shape={"M": m, "N": n, "K": k},
        target_metric=metric,
        fallback_reason=reason,
        planner_latency_ms=latency_ms,
        planner_reason=planner_reason,
        round_index=round_index,
        total_rounds=total_rounds,
    )


def _invoke_external_planner(request: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], float]:
    cmd = os.getenv("TRITON_PIM_LLM_PLANNER_CMD", "")
    if not cmd and _DEFAULT_PLANNER_SCRIPT.exists():
        cmd = _default_planner_command()
    elif cmd:
        cmd = _migrate_missing_workspace_command(cmd)
    if not cmd:
        return None, "planner_command_missing", 0.0

    timeout_ms = _read_int_env("TRITON_PIM_LLM_PLANNER_TIMEOUT_MS", _DEFAULT_TIMEOUT_MS)
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            shlex.split(cmd),
            input=json.dumps(request),
            text=True,
            capture_output=True,
            timeout=timeout_ms / 1000.0,
            check=False,
        )
    except subprocess.TimeoutExpired:
        latency = (time.perf_counter() - start) * 1000.0
        return None, "planner_timeout", latency
    except OSError as exc:
        latency = (time.perf_counter() - start) * 1000.0
        return None, f"planner_exec_error:{exc.__class__.__name__}", latency

    latency = (time.perf_counter() - start) * 1000.0
    if proc.returncode != 0:
        return None, f"planner_nonzero_exit:{proc.returncode}", latency

    try:
        return json.loads(proc.stdout), None, latency
    except json.JSONDecodeError:
        return None, "planner_invalid_json", latency


def _default_planner_command() -> str:
    return f"{sys.executable} {_DEFAULT_PLANNER_SCRIPT}"


def _migrate_missing_workspace_command(cmd: str) -> str:
    parts = shlex.split(cmd)
    for part in parts:
        if part.endswith("openai_pim_planner.py") and not Path(part).exists() and _DEFAULT_PLANNER_SCRIPT.exists():
            return _default_planner_command()
    return cmd


def _validate_response(
    response: Dict[str, Any],
    m: int,
    n: int,
    k: int,
    ndpu: int,
    max_returned: int,
) -> Tuple[List[Dict[str, Any]], List[str], List[str], List[str], Optional[str], Optional[str]]:
    candidates = response.get("candidates")
    if candidates is None and "selected_candidate_ids" in response:
        return [], [], [], [], "planner_returned_legacy_candidate_ids", _string_or_none(response.get("reason"))
    if not isinstance(candidates, list):
        return [], [], [], [], "planner_candidates_not_list", _string_or_none(response.get("reason"))

    raw_ids: List[str] = []
    valid_ids: List[str] = []
    invalid_ids: List[str] = []
    seen: Set[str] = set()
    valid_candidates: List[Dict[str, Any]] = []

    for item in candidates:
        parsed, invalid_id = _parse_candidate(item)
        if parsed is None:
            invalid_ids.append(invalid_id)
            continue

        cid = candidate_id(
            parsed["tile_m"],
            parsed["tile_n"],
            parsed["tile_k"],
            parsed["worker_count"],
            parsed["tasklets_per_worker"],
            parsed.get("binary_id", ""),
        )
        raw_ids.append(cid)
        invalid_reason = _candidate_invalid_reason(parsed, m, n, k, ndpu)
        if invalid_reason is not None:
            invalid_ids.append(f"{cid}:{invalid_reason}")
            continue
        if cid in seen:
            continue
        seen.add(cid)
        valid_ids.append(cid)
        valid_candidates.append({"id": cid, **parsed})

    valid_ids = valid_ids[:max_returned]
    valid_candidates = valid_candidates[:max_returned]
    if not raw_ids:
        return [], raw_ids, valid_ids, invalid_ids, "planner_empty_candidates", _string_or_none(response.get("reason"))
    if not valid_ids:
        return [], raw_ids, valid_ids, invalid_ids, "planner_all_candidates_invalid", _string_or_none(response.get("reason"))

    return valid_candidates, raw_ids, valid_ids, invalid_ids, None, _string_or_none(response.get("reason"))


def _parse_candidate(item: Any) -> Tuple[Optional[Dict[str, Any]], str]:
    if not isinstance(item, dict):
        return None, repr(item)
    try:
        worker_count = int(item.get("worker_count", item.get("ACTIVE_DPUS")))
        parsed: Dict[str, Any] = {
            "tile_m": int(item.get("tile_m", item.get("BLOCK_M"))),
            "tile_n": int(item.get("tile_n", item.get("BLOCK_N"))),
            "tile_k": int(item.get("tile_k", item.get("BLOCK_K"))),
            "worker_count": worker_count,
            "tasklets_per_worker": int(item.get("tasklets_per_worker", item.get("TASKLETS_PER_WORKER", 16))),
            "binary_id": str(item.get("binary_id", "")),
        }
    except (TypeError, ValueError):
        return None, f"{item!r}:missing_or_invalid_vendor_neutral_candidate"
    if not parsed["binary_id"]:
        binary = _binary_request()
        parsed["binary_id"] = str(binary.get("binary_id", ""))
    return parsed, ""


def _candidate_invalid_reason(candidate: Dict[str, Any], m: int, n: int, k: int, ndpu: int) -> Optional[str]:
    del m, n, k  # Shape is provided for future WRAM/MRAM fit checks.
    if candidate["worker_count"] <= 0:
        return "worker_count_not_positive"
    if candidate["worker_count"] > ndpu:
        return "worker_count_exceeds_budget"
    if candidate["tasklets_per_worker"] <= 0:
        return "tasklets_per_worker_not_positive"
    return None


def _string_or_none(value: Any) -> Optional[str]:
    return value if isinstance(value, str) else None


def _configs_from_candidates(candidates: Iterable[Dict[str, Any]]) -> List[Any]:
    configs = []
    for item in candidates:
        configs.append(triton.Config({
            "BLOCK_M": int(item["tile_m"]),
            "BLOCK_N": int(item["tile_n"]),
            "BLOCK_K": int(item["tile_k"]),
            "ACTIVE_DPUS": int(item["worker_count"]),
        }))
    return configs


def select_pim_mm_configs(
    m: int,
    n: int,
    k: int,
    ndpu: int,
    block_sizes: Iterable[Tuple[int, int, int]],
    dpu_candidates: Callable[[int, int], List[int]],
    lut_best: Optional[Dict[str, Any]] = None,
    round_index: int = 1,
    total_rounds: int = 1,
    round_feedback: Optional[List[Dict[str, Any]]] = None,
) -> PlannerResult:
    """Return planner-selected configs or a fallback event for the caller."""
    metric = target_metric()
    result_key = (m, n, k, ndpu, metric, round_index, _feedback_signature(round_feedback))
    cached = _PLANNER_RESULTS.get(result_key)
    if cached is not None:
        remember_planner_event(cached.event)
        return cached

    max_returned = _read_int_env("TRITON_PIM_LLM_TOPK", _DEFAULT_TOPK)
    seed_candidates = make_seed_candidates(m, n, k, ndpu, block_sizes, dpu_candidates)
    request = _build_request(
        m, n, k, ndpu, seed_candidates, lut_best, max_returned, metric,
        round_index=round_index,
        total_rounds=total_rounds,
        round_feedback=round_feedback,
    )

    response, failure, latency_ms = _invoke_external_planner(request)
    if failure is not None or response is None:
        event = _fallback_event(
            m, n, k, metric, failure or "planner_no_response", latency_ms,
            round_index=round_index,
            total_rounds=total_rounds,
        )
        remember_planner_event(event)
        result = PlannerResult([], event, used_fallback=True)
        _PLANNER_RESULTS[result_key] = result
        return result

    generated, raw_ids, valid_ids, invalid_ids, fallback_reason, planner_reason = _validate_response(
        response, m, n, k, ndpu, max_returned
    )
    if fallback_reason is None:
        generated, valid_ids, duplicate_ids = _remove_repeated_candidates(
            generated,
            round_feedback,
            allow_best_repeat=(round_index == total_rounds),
        )
        invalid_ids.extend([f"{cid}:already_measured" for cid in duplicate_ids])
        if not valid_ids:
            fallback_reason = "planner_all_candidates_repeated"
    event = PlannerEvent(
        shape={"M": m, "N": n, "K": k},
        target_metric=metric,
        selected_candidate_ids=raw_ids,
        valid_candidate_ids=valid_ids,
        invalid_candidate_ids=invalid_ids,
        fallback_reason=fallback_reason,
        planner_latency_ms=latency_ms,
        planner_reason=planner_reason,
        round_index=round_index,
        total_rounds=total_rounds,
    )
    remember_planner_event(event)
    if fallback_reason is not None:
        result = PlannerResult([], event, used_fallback=True)
        _PLANNER_RESULTS[result_key] = result
        return result

    result = PlannerResult(_configs_from_candidates(generated), event, used_fallback=False)
    _PLANNER_RESULTS[result_key] = result
    return result


def _remove_repeated_candidates(
    generated: List[Dict[str, Any]],
    round_feedback: Optional[List[Dict[str, Any]]],
    allow_best_repeat: bool,
) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    measured = _flatten_round_measurements(round_feedback)
    measured_ids = {item["id"] for item in measured}
    if allow_best_repeat and measured:
        best_id = min(measured, key=lambda item: item["p50_ms"])["id"]
        measured_ids.discard(best_id)

    kept = []
    kept_ids = []
    removed_ids = []
    for item in generated:
        cid = item["id"]
        if cid in measured_ids:
            removed_ids.append(cid)
            continue
        kept.append(item)
        kept_ids.append(cid)
    return kept, kept_ids, removed_ids


def _feedback_signature(round_feedback: Optional[List[Dict[str, Any]]]) -> str:
    if not round_feedback:
        return ""
    raw = json.dumps(round_feedback, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _shape_key(shape: Dict[str, int]) -> Tuple[int, int, int]:
    return int(shape["M"]), int(shape["N"]), int(shape["K"])


def remember_planner_event(event: PlannerEvent) -> None:
    _LATEST_EVENTS[_shape_key(event.shape)] = event


def consume_planner_event(shape: Dict[str, int]) -> Optional[PlannerEvent]:
    return _LATEST_EVENTS.pop(_shape_key(shape), None)


def _config_kwargs(config: Optional[Any]) -> Optional[Dict[str, Any]]:
    if config is None:
        return None
    kwargs = getattr(config, "kwargs", None)
    if kwargs is None:
        return None
    if all(key in kwargs for key in ("BLOCK_M", "BLOCK_N", "BLOCK_K", "ACTIVE_DPUS")):
        return {
            "tile_m": int(kwargs["BLOCK_M"]),
            "tile_n": int(kwargs["BLOCK_N"]),
            "tile_k": int(kwargs["BLOCK_K"]),
            "worker_count": int(kwargs["ACTIVE_DPUS"]),
        }
    return dict(kwargs)


def _serialize_timings(timings: Optional[Dict[Any, Any]]) -> List[Dict[str, Any]]:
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


def write_feedback_jsonl(
    event: Optional[PlannerEvent],
    best_config: Optional[Any],
    timings: Optional[Dict[Any, Any]],
    rounds: Optional[List[Dict[str, Any]]] = None,
    cache_hit: bool = False,
) -> None:
    if event is None and not cache_hit:
        return

    record = {
        "shape": event.shape if event is not None else None,
        "target_metric": event.target_metric if event is not None else target_metric(),
        "selected_candidate_ids": event.selected_candidate_ids if event is not None else [],
        "valid_candidate_ids": event.valid_candidate_ids if event is not None else [],
        "invalid_candidate_ids": event.invalid_candidate_ids if event is not None else [],
        "best_config": _config_kwargs(best_config),
        "timings_ms": _serialize_timings(timings),
        "fallback_reason": event.fallback_reason if event is not None else None,
        "planner_latency_ms": event.planner_latency_ms if event is not None else None,
        "planner_reason": event.planner_reason if event is not None else None,
        "round_index": event.round_index if event is not None else None,
        "total_rounds": event.total_rounds if event is not None else None,
        "rounds": rounds or [],
        "cache_hit": cache_hit,
    }

    _append_feedback_to_shape_cache(record)
    explicit_jsonl_path = os.getenv("TRITON_PIM_LLM_FEEDBACK_PATH", "")
    if explicit_jsonl_path:
        _append_feedback_jsonl(explicit_jsonl_path, record)


def write_cache_hit_feedback_jsonl(shape: Optional[Dict[str, int]], best_config: Optional[Any]) -> None:
    if shape is None:
        return
    event = PlannerEvent(shape=shape, target_metric=target_metric())
    write_feedback_jsonl(event, best_config, None, cache_hit=True)


def _append_feedback_to_shape_cache(record: Dict[str, Any]) -> None:
    shape = record.get("shape")
    if not isinstance(shape, dict):
        return
    try:
        m, n, k = int(shape["M"]), int(shape["N"]), int(shape["K"])
    except (KeyError, TypeError, ValueError):
        return

    path = _lut_cache_file(m, n, k)
    payload: Dict[str, Any] = {}
    if path.exists():
        try:
            with open(path) as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                payload = loaded
        except Exception:
            payload = {}

    payload.setdefault("shape", {"M": m, "N": n, "K": k})
    if record.get("rounds"):
        payload["rounds"] = record["rounds"]

    compact = dict(record)
    compact.pop("rounds", None)
    events = payload.setdefault("planner_events", [])
    events.append(compact)
    payload["planner_events"] = events[-256:]
    payload["last_planner_event"] = compact

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def _append_feedback_jsonl(path: str, record: Dict[str, Any]) -> None:
    if "workspace/llm_pim_planner" in path:
        path = str(_DEFAULT_FEEDBACK_PATH)
    feedback_path = Path(path)
    feedback_path.parent.mkdir(parents=True, exist_ok=True)
    with open(feedback_path, "a") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
