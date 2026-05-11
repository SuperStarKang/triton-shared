"""Vendor package loader for prebuilt-binary PIM backends."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


_ROOT = Path(__file__).resolve().parents[1]
_VENDORS_ROOT = _ROOT / "vendors"


class VendorPackageError(RuntimeError):
    pass


@dataclass(frozen=True)
class VendorPackage:
    root: Path
    package_name: str
    vendor: str
    vendor_id: int
    adapter_library: str
    payload: Dict[str, Any]
    hardware_metadata: Dict[str, Any]
    binary_metadata: Dict[str, Dict[str, Any]]

    @property
    def adapter_path(self) -> Optional[Path]:
        if self.adapter_library == "__python_mock__":
            return None
        return self.root / self.adapter_library


def resolve_vendor_root(vendor_root: str | os.PathLike[str] | None = None) -> Path:
    if vendor_root:
        return Path(vendor_root)
    if os.getenv("TRITON_PIM_VENDOR_ROOT"):
        return Path(os.environ["TRITON_PIM_VENDOR_ROOT"])
    if os.getenv("TRITON_PIM_VENDOR_PACKAGE"):
        return Path(os.environ["TRITON_PIM_VENDOR_PACKAGE"])
    if os.getenv("TRITON_PIM_VENDOR", "").upper() == "MOCK":
        return _VENDORS_ROOT / "mock"
    upmem = _VENDORS_ROOT / "upmem"
    if upmem.exists():
        return upmem
    if os.getenv("TRITON_PIM_LIB") or os.getenv("TRITON_PIM_DPU_BINARY"):
        return upmem
    return _VENDORS_ROOT / "mock"


def load_vendor_package(vendor_root: str | os.PathLike[str] | None = None) -> VendorPackage:
    root_or_file = resolve_vendor_root(vendor_root)
    package_file = root_or_file if root_or_file.name == "package.json" else root_or_file / "package.json"
    if not package_file.exists():
        raise VendorPackageError(f"PIM vendor package not found: {package_file}")
    try:
        payload = json.loads(package_file.read_text())
    except Exception as exc:
        raise VendorPackageError(f"failed to read PIM vendor package {package_file}: {exc}") from exc

    adapter = payload.get("adapter")
    if isinstance(adapter, str):
        adapter = {"library": adapter}
    if not isinstance(adapter, dict):
        raise VendorPackageError("PIM vendor package is missing adapter metadata")
    library = str(adapter.get("library", ""))
    if not library:
        raise VendorPackageError("PIM vendor package adapter.library is empty")

    package = VendorPackage(
        root=package_file.parent,
        package_name=str(payload.get("package_name", package_file.parent.name)),
        vendor=str(payload.get("vendor", "")),
        vendor_id=int(payload.get("vendor_id", 0)),
        adapter_library=library,
        payload=payload,
        hardware_metadata=_load_hardware_metadata(package_file.parent, payload),
        binary_metadata=_load_binary_metadata(package_file.parent, payload),
    )
    if package.adapter_path is not None and not package.adapter_path.exists():
        legacy_upmem = package.vendor.upper() == "UPMEM" and (
            os.getenv("TRITON_PIM_LIB") or os.getenv("TRITON_PIM_DPU_BINARY")
        )
        if not legacy_upmem:
            raise VendorPackageError(f"PIM adapter library not found: {package.adapter_path}")
    return package


def _load_hardware_metadata(root: Path, payload: Dict[str, Any]) -> Dict[str, Any]:
    hardware = payload.get("hardware", "hardware.json")
    if not hardware:
        return {}
    path = root / str(hardware)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except Exception as exc:
        raise VendorPackageError(f"failed to read PIM hardware metadata {path}: {exc}") from exc
    return data if isinstance(data, dict) else {}


def _load_binary_metadata(root: Path, payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    binary_root = root / str(payload.get("binaries", "binaries"))
    if not binary_root.exists():
        return {}
    result: Dict[str, Dict[str, Any]] = {}
    for path in sorted(binary_root.rglob("binary.json")):
        try:
            data = json.loads(path.read_text())
        except Exception as exc:
            raise VendorPackageError(f"failed to read PIM binary metadata {path}: {exc}") from exc
        if not isinstance(data, dict):
            continue
        binary_id = data.get("binary_id")
        if binary_id:
            item = dict(data)
            item.setdefault("metadata_path", str(path))
            result[str(binary_id)] = item
    return result
