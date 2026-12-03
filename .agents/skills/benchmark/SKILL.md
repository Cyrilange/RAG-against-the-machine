---
name: benchmark
description: Measure CPU build and search time, peak RSS, public Recall@K, or Moulinette compatibility.
---

# Benchmark

1. Use the public dataset layout in README.md. Record commit and dirty diff, CPU and RAM, Python/SQLite/model versions, model cache status, corpus, k, chunk size and retrieval mode. Isolate index and output paths by mode and run trials serially.
2. On Linux use GNU `/usr/bin/time -v` before the full CLI invocation to collect wall time and peak RSS. Time `uv run python -m src index --index_path "$db"` and the top-10 `search_dataset` invocation separately. Match inputs and cold/warm conditions across runs. For the historical 200-question timing use 199 public questions plus one repeat in a separate timing dataset. Keep scoring datasets intact.
3. Score docs and code separately with `uv run python -m src evaluate --student_search_results_path "$prediction" --dataset_path "$reference"` and `./moulinette-ubuntu evaluate_student_search_results "$prediction" "$reference" --k 10 --max_context_length 2000`. Use the same Moulinette cutoff as the exported search results. Save raw outputs and verify the validity line and Recall@5. Use the supplied PDFs or README for targets.
4. Compare with AGENTS.md. Report scope, cutoffs, timings, peak RSS and deviations. Mark missing attachments or runs explicitly. Seek authorization before long generation measurements.

Validate comparable workloads, both recall thresholds, and CPU limits. Keep historical values labeled as historical.
