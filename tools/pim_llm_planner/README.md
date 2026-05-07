# PIM LLM Planner Tools

This directory contains external tools used by the Triton-Shared PIM LLM
planner path.

For the full runtime/autotune/cache design, see:

```text
docs/pim-llm-autotune-architecture.md
```

## Files

- `openai_pim_planner.py`
  - Reads planner request JSON from stdin.
  - Calls the OpenAI API through the Python SDK.
  - Writes planner response JSON to stdout.

- Per-shape PIM autotune JSON
  - Runtime feedback, measurement history, planner events, bad-pattern
    analysis, and the measured best config are stored in one canonical file:
    `$TRITON_CACHE_DIR/pim_autotune/M{M}_N{N}_K{K}.json`.
  - If `TRITON_CACHE_DIR` is unset, the default base directory is
    `~/.triton/cache`.

## Default Backend Paths

When `TRITON_PIM_LLM_PLANNER=1` is set and
`TRITON_PIM_LLM_PLANNER_CMD` is not provided, the backend uses:

```text
tools/pim_llm_planner/openai_pim_planner.py
```

When `TRITON_PIM_LLM_FEEDBACK_PATH` is not provided, no separate JSONL feedback
file is written.  Planner feedback is appended to the same per-shape cache:

```text
~/.triton/cache/pim_autotune/M{M}_N{N}_K{K}.json
```

If `TRITON_PIM_LLM_FEEDBACK_PATH` is explicitly set, a legacy JSONL debug log is
also written, but it is not the source of truth for cache hit or planner
feedback.

The planner result is cached in-process by `(M, N, K, ndpu, round, feedback)`.
Across processes, `PIMNativeAutotuner` checks the per-shape measured best config
before invoking this external planner.  On cache hit, it runs the cached config
directly.  On cache miss, the planner is called from `PIMNativeAutotuner.run()`,
not from `get_pim_mm_configs()`, so the LLM is part of the autotune flow rather
than the config factory.  `TRITON_PIM_LLM_ROUNDS` controls the number of
feedback rounds used by the autotuner; the default is 3.  Each round's
measurements are passed to the next planner request and persisted in the
per-shape JSON.  The compiler generates deterministic ranked measurements,
bad-pattern hints, and do-not-repeat candidate ids from prior measurements
before calling this tool.
