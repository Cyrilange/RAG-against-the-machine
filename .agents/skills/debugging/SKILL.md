---
name: debugging
description: Reproduce and isolate CLI failures, offset mismatches, bad retrieval, evaluator disagreements or generation regressions.
---

# Debugging

1. Capture the precise command, inputs, stderr and expected outcome. Keep originals and use a temporary index and output. Reproduce through `uv run python -m src` before narrowing.
2. Use `make debug ARGS='search "LoRA adapter" --k 5'` or an equivalent invocation with fixture paths. Trace first divergence across schema, corpus slice, index, ranks, prompt and generated tokens.
3. For evaluator disagreements, run `uv run python -m doctest test.md` and check path equality, question IDs, k and the strict IoU boundary with matched files. For Qwen, replay a saved row instead of rerunning full retrieval or generation.
4. Add a minimal regression if needed, demonstrate the original failure and rerun it with the fix plus a working control.

Validate the root cause with reproducible evidence, the affected CLI path and the relevant static checks.
