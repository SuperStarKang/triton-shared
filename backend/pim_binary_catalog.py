"""Binary catalog built from vendor adapter query_binaries()."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

try:
    from .pim_abi import abi_to_dtype, dtype_to_abi, layout_to_mask, mask_to_layouts
except ImportError:
    from pim_abi import abi_to_dtype, dtype_to_abi, layout_to_mask, mask_to_layouts  # type: ignore[no-redef]


@dataclass(frozen=True)
class PIMBinaryRecord:
    binary_id: str
    op: str
    binary_path: str
    input_dtype: int
    weight_dtype: int
    output_dtype: int
    input_layouts: int
    weight_layouts: int
    output_layouts: int

    @staticmethod
    def from_dict(payload: Dict[str, Any]) -> "PIMBinaryRecord":
        return PIMBinaryRecord(
            binary_id=str(payload["binary_id"]),
            op=str(payload["op"]),
            binary_path=str(payload.get("binary_path", "")),
            input_dtype=dtype_to_abi(payload["input_dtype"]),
            weight_dtype=dtype_to_abi(payload["weight_dtype"]),
            output_dtype=dtype_to_abi(payload["output_dtype"]),
            input_layouts=layout_to_mask(payload.get("input_layouts", ["row_major"])),
            weight_layouts=layout_to_mask(payload.get("weight_layouts", ["row_major"])),
            output_layouts=layout_to_mask(payload.get("output_layouts", ["row_major"])),
        )

    def to_json(self) -> Dict[str, Any]:
        return {
            "binary_id": self.binary_id,
            "op": self.op,
            "binary_path": self.binary_path,
            "input_dtype": abi_to_dtype(self.input_dtype),
            "weight_dtype": abi_to_dtype(self.weight_dtype),
            "output_dtype": abi_to_dtype(self.output_dtype),
            "input_layouts": mask_to_layouts(self.input_layouts),
            "weight_layouts": mask_to_layouts(self.weight_layouts),
            "output_layouts": mask_to_layouts(self.output_layouts),
        }


class BinaryCatalog:
    def __init__(self, records: Iterable[PIMBinaryRecord | Dict[str, Any]]):
        self._records: List[PIMBinaryRecord] = []
        self._by_id: Dict[str, PIMBinaryRecord] = {}
        for item in records:
            record = item if isinstance(item, PIMBinaryRecord) else PIMBinaryRecord.from_dict(item)
            if record.binary_id in self._by_id:
                raise ValueError(f"duplicate PIM binary_id: {record.binary_id}")
            self._records.append(record)
            self._by_id[record.binary_id] = record

    def __iter__(self):
        return iter(self._records)

    def get(self, binary_id: str) -> Optional[PIMBinaryRecord]:
        return self._by_id.get(binary_id)

    def require(self, binary_id: str) -> PIMBinaryRecord:
        record = self.get(binary_id)
        if record is None:
            raise KeyError(f"unknown PIM binary_id: {binary_id}")
        return record

    def find(self, op: str, dtype: Dict[str, str], layout: Dict[str, str]) -> Optional[PIMBinaryRecord]:
        input_dtype = dtype_to_abi(dtype["A"])
        weight_dtype = dtype_to_abi(dtype["B"])
        output_dtype = dtype_to_abi(dtype["C"])
        input_layout = layout_to_mask(layout.get("A", "row_major"))
        weight_layout = layout_to_mask(layout.get("B", "row_major"))
        output_layout = layout_to_mask(layout.get("C", "row_major"))
        for record in self._records:
            if record.op != op:
                continue
            if (record.input_dtype, record.weight_dtype, record.output_dtype) != (
                input_dtype,
                weight_dtype,
                output_dtype,
            ):
                continue
            if not (record.input_layouts & input_layout):
                continue
            if not (record.weight_layouts & weight_layout):
                continue
            if not (record.output_layouts & output_layout):
                continue
            return record
        return None

    def to_json(self) -> List[Dict[str, Any]]:
        return [record.to_json() for record in self._records]
