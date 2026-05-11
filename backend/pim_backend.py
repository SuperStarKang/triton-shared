"""Common PIM backend for vendor packages with prebuilt binaries."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from .pim_abi import tasklets_supported
    from .pim_binary_catalog import BinaryCatalog, PIMBinaryRecord
    from .pim_common_plan import PIMCommonPlan
    from .pim_vendor_adapter import BaseVendorAdapter, load_vendor_adapter
    from .pim_vendor_package import VendorPackage, load_vendor_package
    from .pim_verifier import PlanVerifier
except ImportError:
    from pim_abi import tasklets_supported  # type: ignore[no-redef]
    from pim_binary_catalog import BinaryCatalog, PIMBinaryRecord  # type: ignore[no-redef]
    from pim_common_plan import PIMCommonPlan  # type: ignore[no-redef]
    from pim_vendor_adapter import BaseVendorAdapter, load_vendor_adapter  # type: ignore[no-redef]
    from pim_vendor_package import VendorPackage, load_vendor_package  # type: ignore[no-redef]
    from pim_verifier import PlanVerifier  # type: ignore[no-redef]


DEFAULT_DTYPE = {"A": "int8", "B": "int8", "C": "int32"}
DEFAULT_LAYOUT = {"A": "row_major", "B": "row_major", "C": "row_major"}


class PIMBackendError(RuntimeError):
    pass


class PIMBackend:
    def __init__(self, vendor_root: str | os.PathLike[str] | None = None, cache_dir: str | os.PathLike[str] | None = None):
        self.package: VendorPackage = load_vendor_package(vendor_root)
        self.adapter: BaseVendorAdapter = load_vendor_adapter(self.package)
        self.capability = _merge_capability_metadata(
            self.adapter.query_capability(),
            self.package.hardware_metadata,
        )
        self.catalog = BinaryCatalog(self.adapter.query_binaries())
        self._constraints: Dict[str, Dict[str, Any]] = {
            record.binary_id: _merge_binary_constraints(
                self.adapter.query_constraints(record.binary_id),
                self.package.binary_metadata.get(record.binary_id, {}),
            ) for record in self.catalog
        }
        self.verifier = PlanVerifier(self.capability, self.catalog, self._constraints)
        self.cache_root = Path(cache_dir or os.getenv("TRITON_PIM_CACHE_DIR") or _default_cache_root())
        self.bench_warmup = _read_int_env("TRITON_PIM_VENDOR_BENCH_WARMUP", 1)
        self.bench_repeat = _read_int_env("TRITON_PIM_VENDOR_BENCH_REPEAT", 3)

    def select_binary(self, op: str, dtype: Dict[str, str] | None = None, layout: Dict[str, str] | None = None) -> PIMBinaryRecord:
        record = self.catalog.find(op, dtype or DEFAULT_DTYPE, layout or DEFAULT_LAYOUT)
        if record is None:
            raise PIMBackendError(f"no PIM binary for op={op} dtype={dtype or DEFAULT_DTYPE} layout={layout or DEFAULT_LAYOUT}")
        return record

    def get_constraints(self, binary_id: str) -> Dict[str, Any]:
        if binary_id not in self._constraints:
            self._constraints[binary_id] = _merge_binary_constraints(
                self.adapter.query_constraints(binary_id),
                self.package.binary_metadata.get(binary_id, {}),
            )
        return self._constraints[binary_id]

    def planner_context(
        self,
        op: str,
        dtype: Dict[str, str] | None = None,
        layout: Dict[str, str] | None = None,
    ) -> Dict[str, Any]:
        dtype = dtype or DEFAULT_DTYPE
        layout = layout or DEFAULT_LAYOUT
        binary = self.select_binary(op, dtype, layout)
        constraints = self.get_constraints(binary.binary_id)
        return {
            "vendor": {
                "name": self.package.vendor,
                "vendor_id": self.package.vendor_id,
                "parallelism_unit": _parallelism_unit(self.package.vendor),
                "worker_count_name": _worker_count_name(self.package.vendor),
            },
            "hardware": _compact_hardware_context({
                "max_workers": self.capability["max_workers"],
                "max_tasklets_per_worker": self.capability["max_tasklets_per_worker"],
                "default_tasklets_per_worker": _default_tasklets(constraints, self.capability),
                "worker_local_memory_bytes": self.capability["worker_local_memory_bytes"],
                "worker_private_memory_bytes": self.capability["worker_private_memory_bytes"],
                "alignment_bytes": self.capability["alignment_bytes"],
                "metadata": self.package.hardware_metadata,
            }),
            "binary": {
                **binary.to_json(),
                "dtype": dtype,
                "layouts": layout,
                "constraints": constraints,
                "metadata": self.package.binary_metadata.get(binary.binary_id, {}),
            },
            "binaries": [
                {
                    **record.to_json(),
                    "constraints": self.get_constraints(record.binary_id),
                    "metadata": self.package.binary_metadata.get(record.binary_id, {}),
                }
                for record in self.catalog
            ],
        }

    def build_candidates(
        self,
        op: str,
        shape: Dict[str, int],
        dtype: Dict[str, str] | None = None,
        layout: Dict[str, str] | None = None,
        max_candidates: Optional[int] = None,
    ) -> List[PIMCommonPlan]:
        dtype = dtype or DEFAULT_DTYPE
        layout = layout or DEFAULT_LAYOUT
        binary = self.select_binary(op, dtype, layout)
        constraints = self.get_constraints(binary.binary_id)
        limit = max_candidates or _read_int_env("TRITON_PIM_MAX_CANDIDATES", 32)
        tasklets = _default_tasklets(constraints, self.capability)
        candidates: List[PIMCommonPlan] = []
        seen = set()
        for tm in _tile_values("tile_m", constraints):
            for tn in _tile_values("tile_n", constraints):
                for tk in _tile_values("tile_k", constraints):
                    total_tiles = math.ceil(shape["M"] / tm) * math.ceil(shape["N"] / tn)
                    for workers in _worker_values(constraints, self.capability, total_tiles):
                        plan = PIMCommonPlan(
                            op=op,
                            m=int(shape["M"]),
                            n=int(shape["N"]),
                            k=int(shape["K"]),
                            tile_m=tm,
                            tile_n=tn,
                            tile_k=tk,
                            worker_count=workers,
                            tasklets_per_worker=tasklets,
                            vendor=self.package.vendor,
                            vendor_id=self.package.vendor_id,
                            binary_id=binary.binary_id,
                            input_dtype=dtype["A"],
                            weight_dtype=dtype["B"],
                            output_dtype=dtype["C"],
                            input_layout=layout.get("A", "row_major"),
                            weight_layout=layout.get("B", "row_major"),
                            output_layout=layout.get("C", "row_major"),
                            vendor_params=_vendor_params(self.package.vendor, workers),
                        )
                        cid = plan.candidate_id()
                        if cid in seen:
                            continue
                        seen.add(cid)
                        valid, _errors = self.verifier.verify(plan)
                        if valid:
                            candidates.append(plan)
                            if len(candidates) >= limit:
                                return candidates
        return candidates

    def autotune_or_load_cache(
        self,
        op: str,
        shape: Dict[str, int],
        dtype: Dict[str, str] | None = None,
        layout: Dict[str, str] | None = None,
        buffers: Optional[Dict[str, Any]] = None,
        target_metric: str = "latency_ms",
    ) -> PIMCommonPlan:
        dtype = dtype or DEFAULT_DTYPE
        layout = layout or DEFAULT_LAYOUT
        binary = self.select_binary(op, dtype, layout)
        cache_path = self.cache_file(op, shape, dtype)
        signature = self.cache_signature(op, shape, dtype, layout, binary, target_metric)
        cached = _load_json(cache_path)
        if cached.get("cache_signature") == signature and isinstance(cached.get("best_plan"), dict):
            return PIMCommonPlan.from_json(cached["best_plan"])

        candidates = self.build_candidates(op, shape, dtype, layout)
        if not candidates:
            raise PIMBackendError("no valid PIM candidates after verifier filtering")

        measurements: Dict[str, Any] = dict(cached.get("measurements", {})) if isinstance(cached.get("measurements"), dict) else {}
        best_plan: Optional[PIMCommonPlan] = None
        best_stats: Optional[Dict[str, Any]] = None
        for plan in candidates:
            stats = self._benchmark_plan(plan, buffers or {})
            measurements[plan.candidate_id()] = {
                "plan": plan.to_json(),
                "stats": stats,
            }
            if _score_ms(stats) < _score_ms(best_stats):
                best_plan = plan
                best_stats = stats
        if best_plan is None:
            raise PIMBackendError("PIM autotune produced no measured plan")

        payload = {
            "vendor": self.package.vendor,
            "vendor_id": self.package.vendor_id,
            "op": op,
            "binary_id": binary.binary_id,
            "adapter_hash": self.adapter.adapter_hash(),
            "binary_hash": self.adapter.binary_hash(binary.binary_path),
            "capability_hash": _stable_hash(self.capability),
            "constraints_hash": _stable_hash(self.get_constraints(binary.binary_id)),
            "cache_signature": signature,
            "shape": shape,
            "dtype": dtype,
            "layout": layout,
            "target_metric": target_metric,
            "best_plan": best_plan.to_json(),
            "best_stats": best_stats,
            "measurements": measurements,
            "benchmark": self._benchmark_settings(),
            "analysis": _analysis(measurements),
            "planner_events": cached.get("planner_events", []),
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
        return best_plan

    def plans_from_triton_configs(
        self,
        op: str,
        shape: Dict[str, int],
        configs: List[Any],
        dtype: Dict[str, str] | None = None,
        layout: Dict[str, str] | None = None,
    ) -> List[PIMCommonPlan]:
        dtype = dtype or DEFAULT_DTYPE
        layout = layout or DEFAULT_LAYOUT
        binary = self.select_binary(op, dtype, layout)
        tasklets = _default_tasklets(self.get_constraints(binary.binary_id), self.capability)
        plans = []
        for config in configs:
            plans.append(PIMCommonPlan.from_triton_config(
                config,
                op=op,
                shape=shape,
                vendor=self.package.vendor,
                vendor_id=self.package.vendor_id,
                binary_id=binary.binary_id,
                dtype=dtype,
                layout=layout,
                tasklets_per_worker=tasklets,
                vendor_params=_vendor_params(self.package.vendor, int(config.kwargs["ACTIVE_DPUS"])),
            ))
        return plans

    def benchmark_plans(
        self,
        op: str,
        shape: Dict[str, int],
        plans: List[PIMCommonPlan],
        buffers: Dict[str, Any],
        dtype: Dict[str, str] | None = None,
        layout: Dict[str, str] | None = None,
        target_metric: str = "latency_ms",
        planner_events: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[PIMCommonPlan, Dict[str, Dict[str, Any]]]:
        dtype = dtype or DEFAULT_DTYPE
        layout = layout or DEFAULT_LAYOUT
        if not plans:
            raise PIMBackendError("no PIM plans to benchmark")
        binary = self.select_binary(op, dtype, layout)
        cache_path = self.cache_file(op, shape, dtype)
        signature = self.cache_signature(op, shape, dtype, layout, binary, target_metric)
        cached = _load_json(cache_path)
        measurements: Dict[str, Any] = dict(cached.get("measurements", {})) if isinstance(cached.get("measurements"), dict) else {}
        best_plan: Optional[PIMCommonPlan] = None
        best_stats: Optional[Dict[str, Any]] = None
        measured_now: Dict[str, Dict[str, Any]] = {}
        for plan in plans:
            valid, errors = self.verifier.verify(plan)
            if not valid:
                measured_now[plan.candidate_id()] = {
                    "plan": plan.to_json(),
                    "invalid": True,
                    "errors": errors,
                }
                continue
            stats = self._benchmark_plan(plan, buffers)
            record = {
                "plan": plan.to_json(),
                "stats": stats,
            }
            cid = plan.candidate_id()
            measurements[cid] = record
            measured_now[cid] = record
            if _score_ms(stats) < _score_ms(best_stats):
                best_plan = plan
                best_stats = stats
        if best_plan is None:
            raise PIMBackendError("PIM adapter benchmark produced no measured plan")

        payload = {
            "vendor": self.package.vendor,
            "vendor_id": self.package.vendor_id,
            "op": op,
            "binary_id": binary.binary_id,
            "adapter_hash": self.adapter.adapter_hash(),
            "binary_hash": self.adapter.binary_hash(binary.binary_path),
            "capability_hash": _stable_hash(self.capability),
            "constraints_hash": _stable_hash(self.get_constraints(binary.binary_id)),
            "cache_signature": signature,
            "shape": shape,
            "dtype": dtype,
            "layout": layout,
            "target_metric": target_metric,
            "best_plan": best_plan.to_json(),
            "best_stats": best_stats,
            "measurements": measurements,
            "last_measured_candidate_ids": list(measured_now.keys()),
            "benchmark": self._benchmark_settings(),
            "analysis": _analysis(measurements),
            "planner_events": planner_events if planner_events is not None else cached.get("planner_events", []),
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
        return best_plan, measured_now

    def launch(self, plan: PIMCommonPlan, buffers: Dict[str, Any]) -> Dict[str, Any]:
        valid, errors = self.verifier.verify(plan)
        if not valid:
            raise PIMBackendError(f"invalid PIM launch plan: {errors}")
        return self.adapter.launch_matmul(buffers.get("A"), buffers.get("B"), buffers.get("C"), plan)

    def _benchmark_plan(self, plan: PIMCommonPlan, buffers: Dict[str, Any]) -> Dict[str, Any]:
        for _ in range(self.bench_warmup):
            self.launch(plan, buffers)

        samples = []
        for _ in range(self.bench_repeat):
            samples.append(self.launch(plan, buffers))
        if not samples:
            raise PIMBackendError("PIM adapter benchmark produced no samples")
        return _aggregate_stats(samples)

    def _benchmark_settings(self) -> Dict[str, int]:
        return {
            "warmup": self.bench_warmup,
            "repeat": self.bench_repeat,
        }

    def cache_file(self, op: str, shape: Dict[str, int], dtype: Dict[str, str]) -> Path:
        dtype_key = f"{dtype['A']}_{dtype['B']}_{dtype['C']}"
        return (
            self.cache_root
            / self.package.vendor
            / op
            / dtype_key
            / f"M{shape['M']}_N{shape['N']}_K{shape['K']}.json"
        )

    def cache_signature(
        self,
        op: str,
        shape: Dict[str, int],
        dtype: Dict[str, str],
        layout: Dict[str, str],
        binary: PIMBinaryRecord,
        target_metric: str,
    ) -> Dict[str, Any]:
        return {
            "vendor": self.package.vendor,
            "vendor_id": self.package.vendor_id,
            "adapter_hash": self.adapter.adapter_hash(),
            "binary_id": binary.binary_id,
            "binary_hash": self.adapter.binary_hash(binary.binary_path),
            "capability_hash": _stable_hash(self.capability),
            "constraints_hash": _stable_hash(self.get_constraints(binary.binary_id)),
            "op": op,
            "dtype": dtype,
            "layout": layout,
            "shape": shape,
            "target_metric": target_metric,
            "benchmark": self._benchmark_settings(),
            "planner_signature": _planner_signature(),
        }


def _default_cache_root() -> Path:
    base = os.getenv("TRITON_CACHE_DIR", str(Path.home() / ".triton" / "cache"))
    return Path(base) / "pim_autotune"


def _read_int_env(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, default)))
    except ValueError:
        return default


def _tile_values(name: str, constraints: Dict[str, Any]) -> List[int]:
    values_key = f"{name}_values"
    if values_key in constraints:
        return [int(value) for value in constraints[values_key]]
    minimum = int(constraints[f"min_{name}"])
    maximum = int(constraints[f"max_{name}"])
    power_of_two = bool(constraints.get(f"{name}_power_of_two"))
    base = [8, 16, 32, 64, 128, 256, 512, 1024]
    if not power_of_two:
        base.extend([24, 48, 96, 192, 384])
        base = sorted(set(base))
    return [value for value in base if minimum <= value <= maximum]


def _worker_values(constraints: Dict[str, Any], capability: Dict[str, Any], total_tiles: int) -> List[int]:
    if "worker_values" in constraints:
        del total_tiles
        maximum = int(capability["max_workers"])
        values = [int(value) for value in constraints["worker_values"] if 1 <= int(value) <= maximum]
        return values or [1]
    minimum = int(constraints["min_worker_count"])
    maximum = min(int(constraints["max_worker_count"]), int(capability["max_workers"]), max(1, total_tiles))
    powers = [2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1]
    values = [value for value in powers if minimum <= value <= maximum]
    return values or [minimum]


def _default_tasklets(constraints: Dict[str, Any], capability: Dict[str, Any]) -> int:
    if "tasklets_per_worker_values" in constraints:
        values = [int(value) for value in constraints["tasklets_per_worker_values"]]
        return values[0] if values else 1
    preferred = min(16, int(capability.get("max_tasklets_per_worker", 16) or 16))
    if tasklets_supported(int(constraints.get("supported_tasklets_mask", 0)), preferred):
        return preferred
    for value in range(1, int(capability.get("max_tasklets_per_worker", 16)) + 1):
        if tasklets_supported(int(constraints.get("supported_tasklets_mask", 0)), value):
            return value
    return preferred


def _vendor_params(vendor: str, workers: int) -> Dict[str, Any]:
    if vendor.upper() == "UPMEM":
        return {"active_dpus": workers}
    return {}


def _parallelism_unit(vendor: str) -> str:
    if vendor.upper() == "UPMEM":
        return "dpu"
    if vendor.upper() == "AIMX":
        return "compute_unit"
    return "worker"


def _worker_count_name(vendor: str) -> str:
    if vendor.upper() == "UPMEM":
        return "ACTIVE_DPUS"
    return "worker_count"


def _compact_hardware_context(hardware: Dict[str, Any]) -> Dict[str, Any]:
    metadata = hardware.get("metadata")
    if isinstance(metadata, dict):
        result = dict(metadata)
        result.update({key: value for key, value in hardware.items() if key != "metadata"})
        return result
    return hardware


def _merge_capability_metadata(capability: Dict[str, Any], hardware_metadata: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(capability)
    memory = hardware_metadata.get("memory", {}) if isinstance(hardware_metadata, dict) else {}
    parallelism = hardware_metadata.get("parallelism", {}) if isinstance(hardware_metadata, dict) else {}
    execution = hardware_metadata.get("execution", {}) if isinstance(hardware_metadata, dict) else {}
    if isinstance(parallelism, dict):
        result.setdefault("max_workers", parallelism.get("max_workers"))
    if isinstance(execution, dict):
        result.setdefault("max_tasklets_per_worker", execution.get("max_tasklets_per_worker"))
    if isinstance(memory, dict):
        result.setdefault("worker_local_memory_bytes", memory.get("local_memory_bytes_per_worker"))
        result.setdefault("worker_private_memory_bytes", memory.get("private_memory_bytes_per_worker"))
        result.setdefault("alignment_bytes", memory.get("alignment_bytes"))
    return result


def _merge_binary_constraints(constraints: Dict[str, Any], metadata: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(constraints)
    tiling = metadata.get("tiling", {}) if isinstance(metadata, dict) else {}
    if isinstance(tiling, dict):
        for axis in ("m", "n", "k"):
            item = tiling.get(f"tile_{axis}", {})
            if not isinstance(item, dict):
                continue
            values = item.get("values")
            if isinstance(values, list) and values:
                result[f"tile_{axis}_values"] = [int(value) for value in values]
            if "min" in item:
                result[f"min_tile_{axis}"] = int(item["min"])
            if "max" in item:
                result[f"max_tile_{axis}"] = int(item["max"])
    workers = metadata.get("workers", {}) if isinstance(metadata, dict) else {}
    if isinstance(workers, dict):
        values = workers.get("values", workers.get("preferred"))
        if isinstance(values, list) and values:
            result["worker_values"] = [int(value) for value in values]
        if "min" in workers:
            result["min_worker_count"] = int(workers["min"])
        if "max" in workers:
            result["max_worker_count"] = int(workers["max"])
    tasklets = metadata.get("tasklets_per_worker", {}) if isinstance(metadata, dict) else {}
    if isinstance(tasklets, dict) and isinstance(tasklets.get("values"), list):
        result["tasklets_per_worker_values"] = [int(value) for value in tasklets["values"]]
    memory = metadata.get("memory_model", {}) if isinstance(metadata, dict) else {}
    if isinstance(memory, dict):
        if "requires_aligned_buffers" in memory:
            result["requires_aligned_buffers"] = bool(memory["requires_aligned_buffers"])
        if "alignment_bytes" in memory:
            result["alignment_bytes"] = int(memory["alignment_bytes"])
    return result


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text())
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _stable_hash(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _score_ms(stats: Optional[Dict[str, Any]]) -> float:
    if not stats:
        return float("inf")
    try:
        return float(stats.get("p50_ms", stats.get("total_ms", float("inf"))))
    except (TypeError, ValueError):
        return float("inf")


def _percentile(sorted_values: List[float], fraction: float) -> float:
    if not sorted_values:
        return float("inf")
    idx = min(len(sorted_values) - 1, max(0, int(len(sorted_values) * fraction)))
    return sorted_values[idx]


def _aggregate_stats(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    valid_samples = []
    for sample in samples:
        try:
            total_ms = float(sample["total_ms"])
        except (KeyError, TypeError, ValueError):
            continue
        valid_samples.append((total_ms, sample))
    if not valid_samples:
        raise PIMBackendError("PIM adapter benchmark samples did not include total_ms")

    valid_samples.sort(key=lambda item: item[0])
    totals = [item[0] for item in valid_samples]
    p20 = _percentile(totals, 0.2)
    p50 = totals[len(totals) // 2]
    p80 = _percentile(totals, 0.8)
    median_sample = dict(valid_samples[len(valid_samples) // 2][1])
    breakdown = {
        key: median_sample.get(key)
        for key in (
            "pack_ms",
            "h2d_ms",
            "compute_ms",
            "d2h_ms",
            "scatter_ms",
            "h2d_bytes",
            "d2h_bytes",
            "worker_count",
            "waves",
        )
        if key in median_sample
    }

    aggregate = dict(median_sample)
    aggregate.update({
        "total_ms": p50,
        "p50_ms": p50,
        "p20_ms": p20,
        "p80_ms": p80,
        "samples_ms": totals,
        "breakdown": breakdown,
        "samples": [dict(sample) for _total, sample in valid_samples],
    })
    return aggregate


def _planner_signature() -> Dict[str, Any]:
    return {
        "enabled": os.getenv("TRITON_PIM_LLM_PLANNER", ""),
        "cmd": os.getenv("TRITON_PIM_LLM_PLANNER_CMD", ""),
        "lut_cache_hit": os.getenv("TRITON_PIM_LUT_CACHE_HIT", "1"),
        "rounds": os.getenv("TRITON_PIM_LLM_ROUNDS", ""),
        "topk": os.getenv("TRITON_PIM_LLM_TOPK", ""),
        "vendor_backend": os.getenv("TRITON_PIM_VENDOR_BACKEND", ""),
        "vendor_root": os.getenv("TRITON_PIM_VENDOR_ROOT", ""),
        "vendor_package": os.getenv("TRITON_PIM_VENDOR_PACKAGE", ""),
        "vendor_bench_warmup": os.getenv("TRITON_PIM_VENDOR_BENCH_WARMUP", ""),
        "vendor_bench_repeat": os.getenv("TRITON_PIM_VENDOR_BENCH_REPEAT", ""),
    }


def _analysis(measurements: Dict[str, Any]) -> Dict[str, Any]:
    records = []
    for candidate_id, item in measurements.items():
        stats = item.get("stats", {})
        try:
            total_ms = float(stats.get("p50_ms", stats["total_ms"]))
        except (KeyError, TypeError, ValueError):
            continue
        records.append((total_ms, candidate_id))
    records.sort()
    return {
        "best_candidate_id": records[0][1] if records else None,
        "worst_candidate_id": records[-1][1] if records else None,
        "num_measurements": len(records),
    }
