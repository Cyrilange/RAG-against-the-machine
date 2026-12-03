# TODO

Updated 30 November 2026 against `en.subject.pdf` v2.0. All six mandatory CLI commands are implemented.

## Before the defense

- [x] **Fix recall at the 5% overlap boundary.** Both evaluators score 4%, 5% and 6% overlap as 0, 0 and 1 respectively. Run `make test-doctest` to repeat the regression check.

- [x] **Improve grounding on the two reproduced code questions.** With the same top-5 sources, CPU Qwen now returns **1** when `has_groups=False` and identifies **`sampling_metadata.skip_sampler_cpu_output`** with both branches correct. False gives immediate Pythonized results and true defers Pythonization. The previous prompt abstained on the first question and attributed the second decision to the sampling type.
- [x] **Repeat the official public benchmark locally.** On 30 November the supplied Moulinette accepted both freshly generated top-10 result files. Recall@5 was **86.0% docs** (100 questions, target 80%) and **59.6% code** (99 questions, target 50%). The original corpus produced 27,084 chunks in **8.27 s** (limit 300 s). A separate batch of all 199 questions plus one repeat took **9.50 s** (limit 90 s for 200 questions).
- [x] **Run the full answer walkthrough in §VI.7.2.** The top-10 docs batch finished on CPU in **1 h 59 min**. All 100 rows passed schema validation and preserved the input IDs, order, questions, ranked sources and `k`. All 729 distinct cited spans matched the corpus and the index. Two rows returned the configured fallback.
- [ ] **Improve documentation answers using the six reviewed rows.** Repeat these cases before another full CPU run. Compare a shorter evidence window with the current docs prompt on row 1, check the answer token limit on row 16, and inspect retrieval for row 51. Keep rows 36 and 100 as working controls. Row numbers below are one-based in `dataset_docs_public.json`.

  | Row | Finding from the saved answer and its sources |
  | ---: | --- |
  | 1 | At `k=10`, Qwen copied a tracing URL from rank 8. Rank 1 explicitly gives `POST /v1/load_lora_adapter`. The smaller `k=5` check answered correctly. |
  | 16 | Qwen identified the `LLM` class. Its example stopped midway through the list of prompts, before showing the GPTQModel constructor call available at rank 3. |
  | 36 | The AWS Neuron source-build steps matched the first excerpt. |
  | 51 | The top 10 missed the labeled passage. Qwen listed configuration categories. The reference groups usage into inference and serving, deployment, and training. |
  | 76 | Qwen gave `${MARLIN_ARCHS}`. Rank 5 lists the requested Marlin MoE targets explicitly as `8.0`, `8.7` and `9.0+PTX`. |
  | 100 | The VLM2Vec answer gave `--runner pooling`, as required by the first excerpt. |

- [ ] **Finish the submission check.** Include the working-tree changes and both untracked modules, `src/indexing/embeddings.py` and `src/retrieval/semantic.py`, when preparing the submission. The current CLI imports them even in lexical mode. Keep the local `data/datasets` symlink and generated artifacts out of Git. Have a peer run the documented workflow from a clean checkout.

## Checks already run

| Check | Result |
| --- | --- |
| Installation and static checks | Plain `uv sync` installed 40 packages in an empty environment on Python 3.14.6. `make lint` and strict mypy passed across all 15 project Python files, including the bonus modules. |
| SQLite recovery and indexing | SQLite’s `PRAGMA quick_check` passed. Rebuilding from the 1,847 nonempty files reconstructed from its stored text took **4.81 s**. All **27,084** chunk texts, paths, offsets and row IDs matched the saved index. Every span was 1–2,000 characters. |
| BM25 search | All **100 docs** rankings matched the saved top 10 and all **99 code** rankings matched the saved top 5. A separate top-10 batch of **200 questions** (199 saved questions plus one repeat) took **3.94 s**. |
| CLI and validation | On a temporary Python/Markdown corpus, the local evaluator and the Moulinette both scored the two exact matches at 100% Recall@5. Empty and nonsense queries, zero or invalid `k`, invalid chunk sizes, missing inputs, malformed JSON, and attempts to overwrite batch inputs behaved as expected. |
| Answer generation | Both targeted code questions passed. Every row of the full docs batch was validated structurally. Six were also checked against the reference answers and the retrieved passages, with results recorded above. |

## Optional bonuses

The subject grades bonuses after the mandatory workflow passes.

- [x] **Semantic embeddings.** A fresh MiniLM index stored one 384-dimensional vector per chunk. Single and batch search worked on CPU. A query about a “punctured bike tire” ranked the passage about a “flat bicycle tyre” first.
- [x] Measure full-corpus semantic build time, search time and public Recall@5. See the three-mode comparison in README.md.
- [x] **Hybrid retrieval.** Implement span-based reciprocal rank fusion. Offline fixtures cover fusion and the shared JSON format.
- [x] Compare lexical, semantic and hybrid retrieval on the same public questions with the actual MiniLM checkpoint. Hybrid achieves 82.0% docs and 59.6% code Recall@5.
- [x] **Incremental indexing.** Offline fixtures cover edits, additions, deletions, vector reuse, rebuild equivalence of stored spans, and rollback on failure.
- [x] **Caching.** Reuse one prepared semantic index per process and persist bounded query results. Verify warm lexical results and snapshot invalidation.
- [x] **Local HTTP API.** Verify loopback search, answer fallback and invalid requests.
- [x] Replay a grounded HTTP answer with Qwen3-0.6B on CPU. The LoRA answer returned the expected `/v1/load_lora_adapter` endpoint.
