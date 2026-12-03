---
name: rag-architecture
description: Design cross-stage changes for the vLLM RAG pipeline, including new retrieval modes, storage revisions, caching, or a local API.
---

# Rag Architecture

1. Trace the relevant Fire command through schemas, index, ranking and generation. Identify the compatibility boundary and the current behavior to preserve.
2. Sketch the smallest data flow. Keep CLI adapters thin, retain lexical defaults and put index/cache invalidation with the owner of the persisted state. Specify writer ownership and how failure leaves the prior snapshot usable.
3. Identify the workloads that can verify the decision. Use `rg -n 'def |class ' src` and `uv run python -m src` to confirm entry points. Start with a temporary corpus and defer full runs to the benchmark workflow.

Validate with an end-to-end CLI case, compatibility with existing JSON and indexes where affected, and a measured trade-off for added complexity.
