"""
PIM offline profiling tool — generates the disk LUT used by get_pim_mm_configs().

Role
----
This module is an **offline / fallback utility** plus the per-shape measurement
store used by the PIM autotune path.  The canonical autotune path is
@triton.autotune + PIMNativeAutotuner (pim_autotuner.py), which checks the
per-shape best-config cache first, benchmarks candidates on cache miss, and
stores the winner in the same JSON file used as LLM feedback memory.

Use this module when you want to pre-profile a set of GEMM shapes offline and
build a performance LUT that seeds get_pim_mm_configs() with warm-start configs:

    from triton_shared.backend.pim_autotune import get_best_active_dpus
    # (call from a standalone profiling script, not from the kernel)
    best = get_best_active_dpus(m, n, k, bm, bk, bn, ndpu, ...)

The resulting JSON files in $TRITON_CACHE_DIR/pim_autotune/ are then read by
get_pim_mm_configs() as fallback/static hints and by the LLM planner as
best/worst history.  The measured best-config cache is stored in the same
per-shape JSON.

Cache key  : (M, N, K)
Cache value: per (BM, BK, BN) tile config → best_active_dpus + all candidate records
Disk path  : $TRITON_CACHE_DIR/pim_autotune/M{m}_N{n}_K{k}.json
"""

import importlib.util
import json
import os
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# In-memory cache: (m, n, k, bm, bk, bn) -> best_active_dpus
# ---------------------------------------------------------------------------
_cache: dict = {}

# Per (m, n, k) -> {"bm", "bn", "bk", "active_dpus"} from profile table
_best_config_lut: dict = {}

_SWEEP_WARMUP = 1
_SWEEP_REPEAT = 2


# ---------------------------------------------------------------------------
# Disk cache helpers
# ---------------------------------------------------------------------------

def _cache_dir() -> Path:
    base = os.getenv("TRITON_CACHE_DIR", str(Path.home() / ".triton" / "cache"))
    d = Path(base) / "pim_autotune"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cache_file(m: int, n: int, k: int) -> Path:
    return _cache_dir() / f"M{m}_N{n}_K{k}.json"


def _default_upmem_pgemm_root() -> Path:
    return Path(__file__).resolve().parents[1] / "vendors" / "upmem" / "pgemm"


def _is_power_of_two(v: int) -> bool:
    return v > 0 and (v & (v - 1)) == 0


def _is_triton_compatible_tile(bm: int, bn: int, bk: int) -> bool:
    # gemm_autotune.py uses tl.arange(0, BLOCK_*) so all BLOCK_* must be powers of 2.
    return _is_power_of_two(bm) and _is_power_of_two(bn) and _is_power_of_two(bk)


def _load_disk_cache(m: int, n: int, k: int) -> dict:
    p = _cache_file(m, n, k)
    if p.exists():
        try:
            with open(p) as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_disk_cache(m: int, n: int, k: int, data: dict) -> None:
    p = _cache_file(m, n, k)
    with open(p, "w") as f:
        json.dump(data, f, indent=2)


def record_measured_configs(m: int, n: int, k: int, timings: dict) -> None:
    """Merge online autotune measurements into the per-shape PIM LUT.

    The offline profiler records detailed PIM runtime breakdowns.  The Python
    autotuner only receives end-to-end timing quantiles, but persisting those
    measurements still gives the LLM planner useful best/worst history when the
    offline LUT directory is empty.
    """
    if not timings:
        return

    disk_data = _load_disk_cache(m, n, k)
    disk_data.setdefault("schema_version", 2)
    disk_data.setdefault("shape", {"M": m, "N": n, "K": k})
    measurements = disk_data.setdefault("measurements", {})
    for config, timing in timings.items():
        kwargs = getattr(config, "kwargs", {})
        try:
            bm = int(kwargs["BLOCK_M"])
            bn = int(kwargs["BLOCK_N"])
            bk = int(kwargs["BLOCK_K"])
            active_dpus = int(kwargs["ACTIVE_DPUS"])
        except (KeyError, TypeError, ValueError):
            continue

        total_ms = _timing_p50(timing)
        if total_ms is None:
            continue

        tile_key = f"{bm},{bk},{bn}"
        tile_data = disk_data.setdefault(tile_key, {"best_active_dpus": active_dpus, "candidates": []})
        candidates = tile_data.setdefault("candidates", [])
        record = {
            "active_dpus": active_dpus,
            "total_ms": round(total_ms, 3),
            "p20_ms": _timing_at(timing, 1),
            "p80_ms": _timing_at(timing, 2),
            "source": "online_llm_autotune",
        }
        _upsert_candidate_record(candidates, record)
        best = min(candidates, key=lambda item: item.get("total_ms", float("inf")))
        tile_data["best_active_dpus"] = best["active_dpus"]
        _upsert_measurement(
            measurements,
            {
                "BLOCK_M": bm,
                "BLOCK_N": bn,
                "BLOCK_K": bk,
                "ACTIVE_DPUS": active_dpus,
            },
            timing,
        )

    _refresh_measurement_analysis(disk_data)
    _save_disk_cache(m, n, k, disk_data)
    for key in list(_best_config_lut):
        if key[:3] == (m, n, k):
            _best_config_lut.pop(key, None)


def _timing_p50(timing):
    return _timing_at(timing, 0)


def _timing_at(timing, index):
    try:
        if isinstance(timing, (list, tuple)):
            return round(float(timing[index]), 3) if len(timing) > index else None
        return round(float(timing), 3)
    except (TypeError, ValueError):
        return None


def _upsert_candidate_record(candidates: list, record: dict) -> None:
    for idx, item in enumerate(candidates):
        if item.get("active_dpus") == record["active_dpus"] and item.get("source") == record["source"]:
            if record["total_ms"] < item.get("total_ms", float("inf")):
                candidates[idx] = record
            return
    candidates.append(record)


def _candidate_id(config: dict) -> str:
    return (
        f"bm{config['BLOCK_M']}_bn{config['BLOCK_N']}_"
        f"bk{config['BLOCK_K']}_dpus{config['ACTIVE_DPUS']}"
    )


def _upsert_measurement(measurements: dict, config: dict, timing) -> None:
    cid = _candidate_id(config)
    entry = measurements.setdefault(cid, {
        "id": cid,
        "config": config,
        "samples": [],
        "aggregate": {},
    })
    sample = {
        "p50_ms": _timing_at(timing, 0),
        "p20_ms": _timing_at(timing, 1),
        "p80_ms": _timing_at(timing, 2),
        "source": "online_llm_autotune",
        "timestamp": int(time.time()),
    }
    entry["samples"].append(sample)
    _refresh_measurement_entry(entry)


def _refresh_measurement_entry(entry: dict) -> None:
    samples = [s for s in entry.get("samples", []) if s.get("p50_ms") is not None]
    samples.sort(key=lambda item: item["p50_ms"])
    if not samples:
        entry["aggregate"] = {"num_samples": 0}
        return
    entry["aggregate"] = {
        "num_samples": len(samples),
        "best_p50_ms": samples[0]["p50_ms"],
        "median_p50_ms": samples[len(samples) // 2]["p50_ms"],
        "best_sample": samples[0],
    }


def _refresh_measurement_analysis(data: dict) -> None:
    measurements = [
        item for item in data.get("measurements", {}).values()
        if item.get("aggregate", {}).get("best_p50_ms") is not None
    ]
    measurements.sort(key=lambda item: item["aggregate"]["best_p50_ms"])
    best_records = [_analysis_record(item) for item in measurements[:16]]
    worst_records = [_analysis_record(item) for item in reversed(measurements[-16:])]
    data["analysis"] = {
        "best_records": best_records,
        "worst_records": worst_records,
        "bad_patterns": _bad_patterns_from_measurements(measurements),
        "do_not_repeat_candidate_ids": [item["id"] for item in measurements],
    }
    if measurements:
        best = measurements[0]
        data["best_config"] = {
            **best["config"],
            "kwargs": dict(best["config"]),
            "p50_ms": best["aggregate"]["best_p50_ms"],
            "source": "measurement_analysis",
        }


def _analysis_record(item: dict) -> dict:
    return {
        "id": item["id"],
        "config": item["config"],
        "p50_ms": item["aggregate"]["best_p50_ms"],
        "num_samples": item["aggregate"].get("num_samples", 0),
    }


def _bad_patterns_from_measurements(measurements: list) -> list:
    if len(measurements) < 2:
        return []
    best_ms = measurements[0]["aggregate"]["best_p50_ms"]
    bad = [
        item for item in measurements
        if item["aggregate"]["best_p50_ms"] >= best_ms * 1.15
    ]
    patterns = []
    small_bn = sorted({item["config"]["BLOCK_N"] for item in bad if item["config"]["BLOCK_N"] <= 16})
    if small_bn:
        patterns.append(f"BN={small_bn} appeared in slow measured configs")
    high_dpus = sorted({item["config"]["ACTIVE_DPUS"] for item in bad if item["config"]["ACTIVE_DPUS"] >= 2048})
    if high_dpus:
        patterns.append(f"ACTIVE_DPUS={high_dpus} appeared in slow measured configs")
    high_bk = sorted({item["config"]["BLOCK_K"] for item in bad if item["config"]["BLOCK_K"] >= 256})
    if high_bk:
        patterns.append(f"BK={high_bk} should stay near measured winners only")
    return patterns[:6]


def _load_profile_module():
    profile_path = _default_upmem_pgemm_root() / "profiling" / "profile_pim_lut.py"
    spec = importlib.util.spec_from_file_location("pgemm_profile_pim_lut", profile_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load profiler module from {profile_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ensure_lut_cache(m: int, n: int, k: int, ndpu: int, reset_model: bool = False) -> None:
    """Generate the offline LUT on demand when it is missing.

    Runtime policy for the PIM target:
      - If LUT exists: reuse it and skip online autotuning.
      - If LUT does not exist: run the PGEMM profiler once, write the LUT, then
        select the globally best config from that LUT.
    """
    if _cache_file(m, n, k).exists():
        return

    profiler = _load_profile_module()
    dpu_binary = os.getenv(
        "TRITON_PIM_DPU_BINARY",
        str(_default_upmem_pgemm_root() / "dpu" / "gemm_dpu_triton"),
    )
    lib_path = os.getenv(
        "TRITON_PIM_LIB",
        str(_default_upmem_pgemm_root() / "lib" / "libPGEMM.so"),
    )
    os.environ.setdefault("TRITON_PIM_LIB", lib_path)
    os.environ.setdefault("TRITON_PIM_DPU_BINARY", dpu_binary)

    alloc_ndpu = profiler._probe_allocatable_dpus(ndpu, os.environ["TRITON_PIM_DPU_BINARY"])
    if alloc_ndpu <= 0:
        raise RuntimeError("failed to allocate any DPUs for on-demand LUT profiling")
    if alloc_ndpu < ndpu:
        print(
            f"[PIM LUT] requested ndpu={ndpu}, but only {alloc_ndpu} DPUs were allocatable; "
            "capping profiling budget",
            flush=True,
        )
        ndpu = alloc_ndpu

    print(
        f"[PIM LUT] cache miss for M={m} N={n} K={k}; generating LUT on demand",
        flush=True,
    )
    if reset_model:
        print("[PIM LUT] reset_model is ignored; runtime schedule model was removed",
              flush=True)

    tiles = profiler._generate_tile_candidates(
        m, n, k,
        profiler.COARSE_BM_VALUES,
        profiler.COARSE_BN_VALUES,
        profiler.COARSE_BK_VALUES,
    )
    profiler._profile_shape(
        m, n, k, tiles, ndpu, os.environ["TRITON_PIM_DPU_BINARY"],
        refine=True,
        topk=profiler.DEFAULT_TOPK,
    )


# ---------------------------------------------------------------------------
# Sweep helpers
# ---------------------------------------------------------------------------

_MIN_ACTIVE_DPUS = 256  # never sweep below this value

def _dpu_candidates(ndpu: int, total_tiles: int) -> list:
    """Generate active_dpus candidates by halving from max down to _MIN_ACTIVE_DPUS."""
    max_v = min(ndpu, total_tiles)
    candidates = []
    v = max_v
    while v >= _MIN_ACTIVE_DPUS:
        candidates.append(v)
        v //= 2
    # Always include _MIN_ACTIVE_DPUS itself as the floor candidate.
    if not candidates or candidates[-1] != _MIN_ACTIVE_DPUS:
        if _MIN_ACTIVE_DPUS <= max_v:
            candidates.append(_MIN_ACTIVE_DPUS)
    return candidates if candidates else [max(max_v, 1)]


def _sweep(m, n, k, bm, bk, bn, ndpu, transb, schedule_policy, dpu_binary,
           a_ptr, b_ptr, c_ptr, grid_m, grid_n):
    """Sweep all active_dpus candidates for a fixed (M,N,K,BM,BK,BN).

    Returns (best_active_dpus, candidate_records).
    """
    try:
        from . import pim_runtime
    except ImportError:
        import pim_runtime  # type: ignore[no-redef]

    total_tiles = grid_m * grid_n
    candidates = _dpu_candidates(ndpu, total_tiles)

    records = []
    for active_dpus in candidates:
        # warmup
        for _ in range(_SWEEP_WARMUP):
            pim_runtime.pim_launch(
                a_ptr, b_ptr, c_ptr, m, k, n, bm, bk, bn,
                dpu_binary,
                grid_m=grid_m, grid_n=grid_n,
                active_dpus=active_dpus,
            )

        # measure
        times = []
        last_stats = None
        for _ in range(_SWEEP_REPEAT):
            last_stats = pim_runtime.pim_launch(
                a_ptr, b_ptr, c_ptr, m, k, n, bm, bk, bn,
                dpu_binary,
                grid_m=grid_m, grid_n=grid_n,
                active_dpus=active_dpus,
            )
            times.append(last_stats.total_ms)

        times.sort()
        median_ms = times[len(times) // 2]

        records.append({
            "active_dpus":  active_dpus,
            "total_ms":     round(median_ms,               3),
            "pack_ms":      round(last_stats.pack_ms,      3),
            "h2d_ms":       round(last_stats.h2d_ms,       3),
            "compute_ms":   round(last_stats.compute_ms,   3),
            "d2h_ms":       round(last_stats.d2h_ms,       3),
            "scatter_ms":   round(last_stats.scatter_ms,   3),
            "tasks_per_dpu": last_stats.tasks_per_dpu,
            "waves":        last_stats.waves,
        })

    best = min(records, key=lambda r: r["total_ms"])

    return best["active_dpus"], records


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_best_active_dpus(m, n, k, bm, bk, bn, ndpu, transb, schedule_policy,
                         dpu_binary, a_ptr, b_ptr, c_ptr, grid_m, grid_n) -> int:
    """Return the best active_dpus for the given config.

    Runs a sweep on first call; uses in-memory or disk cache on subsequent calls.
    """
    mem_key = (m, n, k, bm, bk, bn)
    if mem_key in _cache:
        return _cache[mem_key]

    # Check disk cache
    disk_data = _load_disk_cache(m, n, k)
    tile_key = f"{bm},{bk},{bn}"
    if tile_key in disk_data:
        best = disk_data[tile_key]["best_active_dpus"]
        _cache[mem_key] = best
        return best

    # Cache miss — run sweep
    print(
        f"[PIM autotune] sweep M={m} N={n} K={k} "
        f"BM={bm} BK={bk} BN={bn} ...",
        flush=True,
    )
    best_dpus, records = _sweep(
        m, n, k, bm, bk, bn, ndpu, transb, schedule_policy, dpu_binary,
        a_ptr, b_ptr, c_ptr, grid_m, grid_n,
    )
    best_ms = min(r["total_ms"] for r in records)
    print(
        f"[PIM autotune] best active_dpus={best_dpus}  ({best_ms:.1f} ms)",
        flush=True,
    )

    # Persist: merge this tile config into the (M,N,K) cache file
    disk_data[tile_key] = {"best_active_dpus": best_dpus, "candidates": records}
    _save_disk_cache(m, n, k, disk_data)

    _cache[mem_key] = best_dpus
    return best_dpus


def get_best_config_lut(m: int, n: int, k: int, ndpu: int):
    """Return the globally best (bm, bn, bk, active_dpus) from disk cache.

    Reads the per-(M,N,K) cache file produced by previous sweep runs and finds
    the Triton-compatible (BM, BN, BK, active_dpus) combination with the
    lowest total_ms, subject to active_dpus <= ndpu.

    Also pre-populates _cache for every tile config found so that subsequent
    get_best_active_dpus() calls inside _launch_pim() are instant hits.

    Returns dict {bm, bn, bk, active_dpus, total_ms} or None if no cache yet.
    """
    lut_key = (m, n, k, ndpu)
    if lut_key in _best_config_lut:
        return _best_config_lut[lut_key]

    disk_data = _load_disk_cache(m, n, k)
    if not disk_data:
        return None

    best = None
    for tile_key, tile_data in disk_data.items():
        parts = tile_key.split(",")
        if len(parts) != 3:
            continue
        try:
            bm, bk, bn = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        if not _is_triton_compatible_tile(bm, bn, bk):
            continue

        candidates = tile_data.get("candidates", [])
        eligible = [c for c in candidates if c["active_dpus"] <= ndpu]
        if not eligible:
            continue

        best_cand = min(eligible, key=lambda c: c["total_ms"])

        # Pre-populate _cache so _launch_pim() skips the sweep entirely
        _cache[(m, n, k, bm, bk, bn)] = best_cand["active_dpus"]

        if best is None or best_cand["total_ms"] < best["total_ms"]:
            best = {
                "bm": bm, "bn": bn, "bk": bk,
                "active_dpus": best_cand["active_dpus"],
                "total_ms":    best_cand["total_ms"],
            }

    if best:
        _best_config_lut[lut_key] = best
        print(
            f"[PIM autotune] LUT  M={m} N={n} K={k} ndpu<={ndpu} → "
            f"BM={best['bm']} BN={best['bn']} BK={best['bk']} "
            f"active_dpus={best['active_dpus']}  ({best['total_ms']:.1f} ms)",
            flush=True,
        )

    return best
