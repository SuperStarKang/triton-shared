"""Vendor-neutral PIM launch plan representation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict

try:
    from .pim_abi import PIMLaunchPlan, dtype_to_abi, layout_to_mask, set_c_string
except ImportError:
    from pim_abi import PIMLaunchPlan, dtype_to_abi, layout_to_mask, set_c_string  # type: ignore[no-redef]


@dataclass(frozen=True)
class PIMCommonPlan:
    op: str
    m: int
    n: int
    k: int
    tile_m: int
    tile_n: int
    tile_k: int
    worker_count: int
    tasklets_per_worker: int
    vendor: str
    vendor_id: int
    binary_id: str
    input_dtype: str
    weight_dtype: str
    output_dtype: str
    input_layout: str = "row_major"
    weight_layout: str = "row_major"
    output_layout: str = "row_major"
    vendor_params: Dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> Dict[str, int]:
        return {"M": self.m, "N": self.n, "K": self.k}

    @property
    def dtype(self) -> Dict[str, str]:
        return {"A": self.input_dtype, "B": self.weight_dtype, "C": self.output_dtype}

    @property
    def layout(self) -> Dict[str, str]:
        return {"A": self.input_layout, "B": self.weight_layout, "C": self.output_layout}

    def candidate_id(self) -> str:
        return (
            f"tm{self.tile_m}_tn{self.tile_n}_tk{self.tile_k}"
            f"_workers{self.worker_count}_tasklets{self.tasklets_per_worker}_{self.binary_id}"
        )

    def to_launch_plan(self) -> PIMLaunchPlan:
        plan = PIMLaunchPlan()
        plan.m = self.m
        plan.n = self.n
        plan.k = self.k
        plan.tile_m = self.tile_m
        plan.tile_n = self.tile_n
        plan.tile_k = self.tile_k
        plan.worker_count = self.worker_count
        plan.tasklets_per_worker = self.tasklets_per_worker
        plan.input_dtype = dtype_to_abi(self.input_dtype)
        plan.weight_dtype = dtype_to_abi(self.weight_dtype)
        plan.output_dtype = dtype_to_abi(self.output_dtype)
        plan.input_layout = layout_to_mask(self.input_layout)
        plan.weight_layout = layout_to_mask(self.weight_layout)
        plan.output_layout = layout_to_mask(self.output_layout)
        set_c_string(plan, "binary_id", self.binary_id)
        return plan

    def to_triton_kwargs(self) -> Dict[str, int]:
        return {
            "BLOCK_M": self.tile_m,
            "BLOCK_N": self.tile_n,
            "BLOCK_K": self.tile_k,
            "ACTIVE_DPUS": self.worker_count,
        }

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(payload: Dict[str, Any]) -> "PIMCommonPlan":
        return PIMCommonPlan(
            op=payload["op"],
            m=int(payload["m"]),
            n=int(payload["n"]),
            k=int(payload["k"]),
            tile_m=int(payload["tile_m"]),
            tile_n=int(payload["tile_n"]),
            tile_k=int(payload["tile_k"]),
            worker_count=int(payload["worker_count"]),
            tasklets_per_worker=int(payload.get("tasklets_per_worker", 0)),
            vendor=payload["vendor"],
            vendor_id=int(payload["vendor_id"]),
            binary_id=payload["binary_id"],
            input_dtype=payload["input_dtype"],
            weight_dtype=payload["weight_dtype"],
            output_dtype=payload["output_dtype"],
            input_layout=payload.get("input_layout", "row_major"),
            weight_layout=payload.get("weight_layout", "row_major"),
            output_layout=payload.get("output_layout", "row_major"),
            vendor_params=dict(payload.get("vendor_params", {})),
        )

    @staticmethod
    def from_triton_config(
        config: Any,
        *,
        op: str,
        shape: Dict[str, int],
        vendor: str,
        vendor_id: int,
        binary_id: str,
        dtype: Dict[str, str],
        layout: Dict[str, str] | None = None,
        tasklets_per_worker: int = 16,
        vendor_params: Dict[str, Any] | None = None,
    ) -> "PIMCommonPlan":
        kwargs = getattr(config, "kwargs", config)
        layout = layout or {"A": "row_major", "B": "row_major", "C": "row_major"}
        return PIMCommonPlan(
            op=op,
            m=int(shape["M"]),
            n=int(shape["N"]),
            k=int(shape["K"]),
            tile_m=int(kwargs["BLOCK_M"]),
            tile_n=int(kwargs["BLOCK_N"]),
            tile_k=int(kwargs["BLOCK_K"]),
            worker_count=int(kwargs["ACTIVE_DPUS"]),
            tasklets_per_worker=int(kwargs.get("TASKLETS_PER_WORKER", tasklets_per_worker)),
            vendor=vendor,
            vendor_id=vendor_id,
            binary_id=binary_id,
            input_dtype=dtype["A"],
            weight_dtype=dtype["B"],
            output_dtype=dtype["C"],
            input_layout=layout.get("A", "row_major"),
            weight_layout=layout.get("B", "row_major"),
            output_layout=layout.get("C", "row_major"),
            vendor_params=vendor_params or {},
        )
