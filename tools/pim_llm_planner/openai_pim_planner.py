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
        "schema_version": 2,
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
        "Generate candidate tiling factors for the requested PIM vendor and prebuilt binary. "
        "Use vendor capability, binary metadata, binary constraints, and LUT profiling "
        "history when available. If request.history.previous_rounds is not "
        "empty, use the measured timings from earlier rounds to avoid slow "
        "patterns and propose better candidates for the next round. "
        "Respect request.history.round_analysis.do_not_repeat_candidate_ids; "
        "do not repeat candidates unless the final round needs to confirm the "
        "current best. Use request.history.round_analysis.bad_patterns as hard "
        "negative guidance. "
        "Return only JSON with schema_version=2, candidates, and reason. "
        "Do not return markdown. "
        "Each candidate must contain integer tile_m, tile_n, tile_k, worker_count, "
        "tasklets_per_worker, and binary_id. "
        "tile_m, tile_n, and tile_k must satisfy request.binary.constraints. "
        "worker_count must be positive and must not exceed the vendor max worker limit. "
        "You are not replacing autotune; you only generate top-k candidates that "
        "Triton/PIM autotune will benchmark."
    )

    prompt = {
        "task": "Generate PIM tiling candidates from hardware and binary metadata.",
        "max_candidates": max_returned,
        "request": req,
        "required_response_example": {
            "schema_version": 2,
            "candidates": [
                {
                    "tile_m": 64,
                    "tile_n": 32,
                    "tile_k": 64,
                    "worker_count": 256,
                    "tasklets_per_worker": 16,
                    "binary_id": "vendor_binary_id"
                }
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

    obj["schema_version"] = int(obj.get("schema_version", 2))
    print(json.dumps(obj))


if __name__ == "__main__":
    main()
