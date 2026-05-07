"""OpenAI-backed external planner for PIM tiling candidates.

Reads planner request JSON from stdin and writes response JSON to stdout.
The compiler validates the generated candidates and falls back if they are
invalid, so this script never needs direct access to Triton internals.
"""

import json
import os
import sys


def _planner_failure(reason):
    return {
        "schema_version": 1,
        "candidates": [],
        "reason": reason,
    }


def _extract_text(response):
    text = getattr(response, "output_text", None)
    if text:
        return text
    chunks = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            value = getattr(content, "text", None)
            if value:
                chunks.append(value)
    return "\n".join(chunks)


def main():
    req = json.load(sys.stdin)
    max_returned = int(req.get("constraints", {}).get("max_returned", 8))

    try:
        from openai import OpenAI
    except Exception as exc:
        print(json.dumps(_planner_failure(f"openai package unavailable: {exc}")))
        return

    client = OpenAI()
    model = os.getenv("TRITON_PIM_LLM_OPENAI_MODEL", "gpt-5.4-mini")

    instructions = (
        "You are a PIM-aware Triton tiling planner. "
        "Generate candidate tiling factors for UPMEM PIM GEMM. "
        "Use hardware metadata, prebuilt binary metadata, and LUT profiling "
        "history when available. If request.history.previous_rounds is not "
        "empty, use the measured timings from earlier rounds to avoid slow "
        "patterns and propose better candidates for the next round. "
        "Respect request.history.round_analysis.do_not_repeat_candidate_ids; "
        "do not repeat candidates unless the final round needs to confirm the "
        "current best. Use request.history.round_analysis.bad_patterns as hard "
        "negative guidance. "
        "Return only JSON with schema_version=1, candidates, and reason. "
        "Do not return markdown. "
        "Each candidate must contain integer BLOCK_M, BLOCK_N, BLOCK_K, ACTIVE_DPUS. "
        "BLOCK_M, BLOCK_N, BLOCK_K must be positive powers of two. "
        "ACTIVE_DPUS must be positive and must not exceed constraints.max_active_dpus. "
        "You are not replacing autotune; you only generate top-k candidates that "
        "Triton/PIM autotune will benchmark."
    )

    prompt = {
        "task": "Generate PIM tiling candidates from hardware and binary metadata.",
        "max_candidates": max_returned,
        "request": req,
        "required_response_example": {
            "schema_version": 1,
            "candidates": [
                {"BLOCK_M": 64, "BLOCK_N": 32, "BLOCK_K": 64, "ACTIVE_DPUS": 256}
            ],
            "reason": "short explanation",
        },
    }

    try:
        response = client.responses.create(
            model=model,
            instructions=instructions,
            input=json.dumps(prompt),
        )
    except Exception as exc:
        print(json.dumps(_planner_failure(f"OpenAI API error: {exc.__class__.__name__}: {exc}")))
        return

    text = _extract_text(response).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        print(json.dumps(_planner_failure("OpenAI response was not valid JSON")))
        return

    if "candidates" not in obj:
        print(json.dumps(_planner_failure("OpenAI response had no candidates")))
        return

    obj["schema_version"] = 1
    print(json.dumps(obj))


if __name__ == "__main__":
    main()
