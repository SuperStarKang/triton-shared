import json
import sys

import triton

from triton.backends.triton_shared import pim_llm_planner as planner


def test_planner_disabled_by_default(monkeypatch):
    monkeypatch.delenv("TRITON_PIM_LLM_PLANNER", raising=False)

    assert planner.planner_enabled() is False


def test_candidate_id_and_pool_order():
    pool = planner.make_seed_candidates(
        128, 64, 32, 256,
        [(64, 64, 32), (64, 64, 32)],
        lambda ndpu, total_tiles: [min(ndpu, total_tiles), min(ndpu, total_tiles)],
    )

    assert pool == [{
        "id": "bm64_bn32_bk64_dpus4",
        "BLOCK_M": 64,
        "BLOCK_N": 32,
        "BLOCK_K": 64,
        "ACTIVE_DPUS": 4,
    }]


def test_validate_response_drops_partial_invalid_generated_candidates():
    selected, raw_ids, valid_ids, invalid_ids, fallback_reason, reason = planner._validate_response(
        {
            "schema_version": 1,
            "candidates": [
                {"BLOCK_M": 64, "BLOCK_N": 32, "BLOCK_K": 64, "ACTIVE_DPUS": 256},
                {"BLOCK_M": 96, "BLOCK_N": 32, "BLOCK_K": 64, "ACTIVE_DPUS": 256},
                {"BLOCK_M": 128, "BLOCK_N": 32, "BLOCK_K": 64, "ACTIVE_DPUS": 256},
            ],
            "reason": "keep valid subset",
        },
        1024,
        1024,
        1024,
        256,
        max_returned=8,
    )

    assert [item["id"] for item in selected] == [
        "bm64_bn32_bk64_dpus256",
        "bm128_bn32_bk64_dpus256",
    ]
    assert raw_ids == [
        "bm64_bn32_bk64_dpus256",
        "bm96_bn32_bk64_dpus256",
        "bm128_bn32_bk64_dpus256",
    ]
    assert valid_ids == [
        "bm64_bn32_bk64_dpus256",
        "bm128_bn32_bk64_dpus256",
    ]
    assert invalid_ids == ["bm96_bn32_bk64_dpus256:BLOCK_M_not_power_of_two"]
    assert fallback_reason is None
    assert reason == "keep valid subset"


def test_validate_response_falls_back_when_all_generated_candidates_invalid():
    selected, raw_ids, valid_ids, invalid_ids, fallback_reason, reason = planner._validate_response(
        {
            "schema_version": 1,
            "candidates": [
                {"BLOCK_M": 96, "BLOCK_N": 32, "BLOCK_K": 64, "ACTIVE_DPUS": 256},
                {"BLOCK_M": 64, "BLOCK_N": 32, "BLOCK_K": 64, "ACTIVE_DPUS": 512},
            ],
            "reason": "bad candidates",
        },
        1024,
        1024,
        1024,
        256,
        max_returned=8,
    )

    assert selected == []
    assert raw_ids == ["bm96_bn32_bk64_dpus256", "bm64_bn32_bk64_dpus512"]
    assert valid_ids == []
    assert invalid_ids == [
        "bm96_bn32_bk64_dpus256:BLOCK_M_not_power_of_two",
        "bm64_bn32_bk64_dpus512:ACTIVE_DPUS_exceeds_budget",
    ]
    assert fallback_reason == "planner_all_candidates_invalid"
    assert reason == "bad candidates"


def test_select_configs_invokes_external_planner_with_target_metric(monkeypatch, tmp_path):
    request_path = tmp_path / "request.json"
    mock_planner = tmp_path / "mock_planner.py"
    mock_planner.write_text(
        "import json, sys\n"
        "req = json.load(sys.stdin)\n"
        f"open({str(request_path)!r}, 'w').write(json.dumps(req))\n"
        "print(json.dumps({\n"
        "  'schema_version': 1,\n"
        "  'candidates': [\n"
        "    {'BLOCK_M': 64, 'BLOCK_N': 32, 'BLOCK_K': 64, 'ACTIVE_DPUS': 4},\n"
        "    {'BLOCK_M': 96, 'BLOCK_N': 32, 'BLOCK_K': 64, 'ACTIVE_DPUS': 4}\n"
        "  ],\n"
        "  'reason': 'mock top-k'\n"
        "}))\n"
    )

    monkeypatch.setenv("TRITON_PIM_LLM_PLANNER_CMD", f"{sys.executable} {mock_planner}")
    monkeypatch.setenv("TRITON_PIM_LLM_TARGET_METRIC", "latency_ms")

    result = planner.select_pim_mm_configs(
        128, 64, 32, 256,
        [(64, 64, 32)],
        lambda ndpu, total_tiles: [min(ndpu, total_tiles)],
        lut_best=None,
    )

    assert result.used_fallback is False
    assert len(result.configs) == 1
    assert result.configs[0].kwargs == {
        "BLOCK_M": 64,
        "BLOCK_N": 32,
        "BLOCK_K": 64,
        "ACTIVE_DPUS": 4,
    }
    assert result.event.invalid_candidate_ids == ["bm96_bn32_bk64_dpus4:BLOCK_M_not_power_of_two"]
    assert result.event.planner_reason == "mock top-k"

    request = json.loads(request_path.read_text())
    assert request["target_metric"] == "latency_ms"
    assert request["binary"]["op"] == "matmul"
    assert "candidate_pool" not in request
    assert "seed_candidates" in request
    assert "lut_summary" in request["history"]
    assert "round_analysis" in request["history"]
    assert request["history"]["round_analysis"]["do_not_repeat_candidate_ids"] == []
    assert request["optimization_menu"][0] == (
        "LLM generates top-k tiling candidates; autotune selects the final measured best"
    )


def test_feedback_jsonl_contains_required_fields(monkeypatch, tmp_path):
    feedback_path = tmp_path / "feedback.jsonl"
    monkeypatch.setenv("TRITON_PIM_LLM_FEEDBACK_PATH", str(feedback_path))

    event = planner.PlannerEvent(
        shape={"M": 128, "N": 64, "K": 32},
        target_metric="latency_ms",
        selected_candidate_ids=["bad"],
        valid_candidate_ids=[],
        invalid_candidate_ids=["bad"],
        fallback_reason="planner_all_candidates_invalid",
        planner_latency_ms=1.5,
        planner_reason="bad ids",
    )
    cfg = triton.Config({
        "BLOCK_M": 64,
        "BLOCK_N": 32,
        "BLOCK_K": 64,
        "ACTIVE_DPUS": 4,
    })

    planner.write_feedback_jsonl(event, cfg, {cfg: [3.0, 2.0, 4.0]})

    record = json.loads(feedback_path.read_text().strip())
    assert record["fallback_reason"] == "planner_all_candidates_invalid"
    assert record["planner_latency_ms"] == 1.5
    assert record["planner_reason"] == "bad ids"
    assert record["best_config"]["BLOCK_M"] == 64
    assert record["timings_ms"][0]["timing_ms"]["p50"] == 3.0
    assert record["rounds"] == []
    assert record["cache_hit"] is False
