---
name: indexing
description: Change or diagnose chunking, character offsets, SQLite schema, embeddings, or index rebuild behavior.
---

# Indexing

1. Trace `chunking.py`, `database.py`, `embeddings.py` and `sources.py` together. Build a fixture with non-ASCII text, line endings, headings, decorated Python definitions, invalid Python and a section exceeding the cap.
2. Use `uv run python -m src index --corpus_path "$fixture" --index_path "$db" --max_chunk_size 2000`. Use a separate target with `--semantic` when testing MiniLM.
3. Use Python sqlite3 in read-only mode to run `PRAGMA quick_check` and compare every stored content with the corresponding text slice. In semantic mode check one 1,536-byte vector per chunk, finite unit norms, and matching IDs.
4. For rebuild changes, compare repeated builds and confirm a failed build preserves the previous index. For incremental work, verify add, edit and delete against a fresh rebuild.

Validate ordered, nonempty chunks with exact slices, the canonical prefix on vLLM paths, the size cap, and transactional consistency.
