"""Verifier for vendor-neutral PIM common plans."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

try:
    from .pim_abi import dtype_to_abi, is_power_of_two, layout_to_mask, tasklets_supported
    from .pim_binary_catalog import BinaryCatalog
    from .pim_common_plan import PIMCommonPlan
except ImportError:
    from pim_abi import dtype_to_abi, is_power_of_two, layout_to_mask, tasklets_supported  # type: ignore[no-redef]
    from pim_binary_catalog import BinaryCatalog  # type: ignore[no-redef]
    from pim_common_plan import PIMCommonPlan  # type: ignore[no-redef]


class PlanVerifier:
    def __init__(self, capability: Dict[str, Any], catalog: BinaryCatalog, constraints_by_binary: Dict[str, Dict[str, Any]]):
        self.capability = capability
        self.catalog = catalog
        self.constraints_by_binary = constraints_by_binary

    def verify(self, plan: PIMCommonPlan) -> Tuple[bool, List[str]]:
        errors: List[str] = []
        record = self.catalog.get(plan.binary_id)
        if record is None:
            return False, [f"unknown binary_id: {plan.binary_id}"]
        constraints = self.constraints_by_binary.get(plan.binary_id)
        if constraints is None:
            return False, [f"missing constraints for binary_id: {plan.binary_id}"]

        if record.op != plan.op:
            errors.append(f"op mismatch: binary={record.op} plan={plan.op}")
        if record.input_dtype != dtype_to_abi(plan.input_dtype):
            errors.append("input dtype mismatch")
        if record.weight_dtype != dtype_to_abi(plan.weight_dtype):
            errors.append("weight dtype mismatch")
        if record.output_dtype != dtype_to_abi(plan.output_dtype):
            errors.append("output dtype mismatch")

        if not (record.input_layouts & layout_to_mask(plan.input_layout)):
            errors.append("input layout unsupported")
        if not (record.weight_layouts & layout_to_mask(plan.weight_layout)):
            errors.append("weight layout unsupported")
        if not (record.output_layouts & layout_to_mask(plan.output_layout)):
            errors.append("output layout unsupported")

        _check_range(errors, "tile_m", plan.tile_m, constraints["min_tile_m"], constraints["max_tile_m"])
        _check_range(errors, "tile_n", plan.tile_n, constraints["min_tile_n"], constraints["max_tile_n"])
        _check_range(errors, "tile_k", plan.tile_k, constraints["min_tile_k"], constraints["max_tile_k"])
        _check_allowed(errors, "tile_m", plan.tile_m, constraints.get("tile_m_values"))
        _check_allowed(errors, "tile_n", plan.tile_n, constraints.get("tile_n_values"))
        _check_allowed(errors, "tile_k", plan.tile_k, constraints.get("tile_k_values"))
        if constraints.get("tile_m_power_of_two") and not is_power_of_two(plan.tile_m):
            errors.append("tile_m must be a power of two")
        if constraints.get("tile_n_power_of_two") and not is_power_of_two(plan.tile_n):
            errors.append("tile_n must be a power of two")
        if constraints.get("tile_k_power_of_two") and not is_power_of_two(plan.tile_k):
            errors.append("tile_k must be a power of two")

        max_workers = min(int(self.capability.get("max_workers", 0)), int(constraints["max_worker_count"]))
        _check_range(errors, "worker_count", plan.worker_count, constraints["min_worker_count"], max_workers)
        _check_allowed(errors, "worker_count", plan.worker_count, constraints.get("worker_values"))
        if not tasklets_supported(int(constraints.get("supported_tasklets_mask", 0)), plan.tasklets_per_worker):
            errors.append(f"tasklets_per_worker unsupported: {plan.tasklets_per_worker}")
        _check_allowed(errors, "tasklets_per_worker", plan.tasklets_per_worker, constraints.get("tasklets_per_worker_values"))
        max_tasklets = int(self.capability.get("max_tasklets_per_worker", 0))
        if max_tasklets and plan.tasklets_per_worker > max_tasklets:
            errors.append(f"tasklets_per_worker exceeds capability: {plan.tasklets_per_worker} > {max_tasklets}")

        alignment = int(constraints.get("alignment_bytes", 0))
        capability_alignment = int(self.capability.get("alignment_bytes", 0))
        if alignment and capability_alignment and alignment > capability_alignment:
            errors.append(f"constraint alignment exceeds capability alignment: {alignment} > {capability_alignment}")

        local_bytes = int(self.capability.get("worker_local_memory_bytes", 0))
        if local_bytes:
            estimated = _estimate_local_memory(plan)
            if estimated > local_bytes:
                errors.append(f"estimated local memory footprint exceeds capability: {estimated} > {local_bytes}")

        return not errors, errors


def _check_range(errors: List[str], name: str, value: int, minimum: int, maximum: int) -> None:
    if int(value) < int(minimum) or int(value) > int(maximum):
        errors.append(f"{name} out of range: {value} not in [{minimum}, {maximum}]")


def _check_allowed(errors: List[str], name: str, value: int, allowed: Any) -> None:
    if not allowed:
        return
    allowed_values = {int(item) for item in allowed}
    if int(value) not in allowed_values:
        errors.append(f"{name} not in allowed values: {value} not in {sorted(allowed_values)}")


def _estimate_local_memory(plan: PIMCommonPlan) -> int:
    input_bytes = 1 if plan.input_dtype == "int8" else 4
    weight_bytes = 1 if plan.weight_dtype == "int8" else 4
    output_bytes = 4 if plan.output_dtype in ("int32", "fp32") else 2
    return (
        plan.tile_m * plan.tile_k * input_bytes
        + plan.tile_k * plan.tile_n * weight_bytes
        + plan.tile_m * plan.tile_n * output_bytes
    )
