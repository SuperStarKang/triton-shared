from triton.backends.triton_shared.pim_abi import (
    PIM_DTYPE_INT8,
    PIM_LAYOUT_ROW_MAJOR,
    dtype_to_abi,
    layout_to_mask,
)
from triton.backends.triton_shared.pim_backend import DEFAULT_DTYPE, DEFAULT_LAYOUT, PIMBackend
from triton.backends.triton_shared.pim_common_plan import PIMCommonPlan


def test_dtype_and_layout_mapping():
    assert dtype_to_abi("int8") == PIM_DTYPE_INT8
    assert layout_to_mask("row_major") == PIM_LAYOUT_ROW_MAJOR


def test_mock_backend_queries(monkeypatch, tmp_path):
    monkeypatch.setenv("TRITON_PIM_VENDOR", "MOCK")
    backend = PIMBackend(cache_dir=tmp_path)

    assert backend.capability["vendor_name"] == "MOCK"
    binary = backend.select_binary("matmul", DEFAULT_DTYPE, DEFAULT_LAYOUT)
    constraints = backend.get_constraints(binary.binary_id)

    assert binary.binary_id == "mock_gemm_int8_i32_v1"
    assert constraints["min_tile_m"] == 32
    assert constraints["max_worker_count"] == 2048


def test_mock_backend_verifier_rejects_invalid_worker(monkeypatch, tmp_path):
    monkeypatch.setenv("TRITON_PIM_VENDOR", "MOCK")
    backend = PIMBackend(cache_dir=tmp_path)
    binary = backend.select_binary("matmul", DEFAULT_DTYPE, DEFAULT_LAYOUT)
    plan = PIMCommonPlan(
        op="matmul",
        m=1024,
        n=1024,
        k=1024,
        tile_m=64,
        tile_n=32,
        tile_k=64,
        worker_count=4096,
        tasklets_per_worker=16,
        vendor="MOCK",
        vendor_id=999,
        binary_id=binary.binary_id,
        input_dtype="int8",
        weight_dtype="int8",
        output_dtype="int32",
    )

    valid, errors = backend.verifier.verify(plan)
    assert not valid
    assert any("worker_count" in error for error in errors)


def test_mock_backend_autotune_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("TRITON_PIM_VENDOR", "MOCK")
    backend = PIMBackend(cache_dir=tmp_path)
    shape = {"M": 1024, "N": 1024, "K": 1024}

    first = backend.autotune_or_load_cache("matmul", shape)
    second = backend.autotune_or_load_cache("matmul", shape)

    assert first == second
    cache_file = backend.cache_file("matmul", shape, DEFAULT_DTYPE)
    assert cache_file.exists()
    assert cache_file.name == "M1024_N1024_K1024.json"


def test_mock_backend_benchmarks_provided_plans(monkeypatch, tmp_path):
    monkeypatch.setenv("TRITON_PIM_VENDOR", "MOCK")
    backend = PIMBackend(cache_dir=tmp_path)
    shape = {"M": 1024, "N": 1024, "K": 1024}
    plans = backend.build_candidates("matmul", shape, max_candidates=2)

    best, measurements = backend.benchmark_plans("matmul", shape, plans, buffers={})

    assert best in plans
    assert len(measurements) == 2
    assert all("stats" in item for item in measurements.values())
    assert all("p50_ms" in item["stats"] for item in measurements.values())
    assert all("p20_ms" in item["stats"] for item in measurements.values())
    assert all("p80_ms" in item["stats"] for item in measurements.values())
    assert all("samples_ms" in item["stats"] for item in measurements.values())
