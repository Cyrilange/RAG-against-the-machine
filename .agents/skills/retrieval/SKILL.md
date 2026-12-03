---
name: retrieval
description: Change BM25, semantic ranking, hybrid search or reciprocal rank fusion while preserving search contracts.
---

# Retrieval

1. Use `rg -n 'ORDER BY|QUERY_IDENTIFIER|argsort|def run_search' src` to locate ranking behavior. Preserve FTS5 ascending rank, identifier phrase boosts and deterministic lexical ties unless measurements justify a change.
2. For semantic work, check MiniLM encoder settings, vector alignment, cosine ranking and ties. For hybrid work, join candidates by stable chunk identity and sum `1 / (c + rank)` using one-based ranks, a documented candidate depth and deterministic ties.
3. Compare `uv run python -m src search "load_lora_adapter" --index_path "$db" --save_path "$out" --k 5` with a paraphrased query. Use `--mode semantic` only with a semantic index.
4. Compare modes using the benchmark skill. Check empty/punctuation questions, zero and excessive k, duplicate candidates, and batch order.

Validate unchanged JSON, deterministic top-k, preserved default lexical behavior, and measured Recall@5 and latency for ranking changes.
