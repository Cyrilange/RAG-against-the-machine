*This project has been created as part of the 42 curriculum by csalamit.*

# RAG against the machine

## Project at a glance

Ask a question about vLLM and the project finds the passages that can answer it. For example, a search about loading a LoRA adapter finds the documentation that lists `POST /v1/load_lora_adapter`.

```mermaid
flowchart TD
    A["vLLM code and documentation"] --> B["1. Split and index the files"]
    B --> C["2. Find the best excerpts"]
    Q["Your question"] --> C
    C --> D["3. Write an answer with Qwen"]
    D --> E["Answer based on the excerpts"]
```

## Description

This project builds a retrieval-augmented generation (RAG) pipeline for the vLLM 0.10.1 codebase. Given a question, the pipeline finds relevant excerpts from source code and documentation. Those excerpts provide the evidence for a local language model to answer the question.

The CLI provides indexing, retrieval, local recall evaluation, and answer generation with `Qwen/Qwen3-0.6B`.

## Instructions

Use Python 3.10 or later with SQLite FTS5 support, `uv`, and the vLLM corpus and question datasets supplied with the assignment. GNU Make provides shortcuts. Run all commands from the repository root.

```sh
uv sync
```

You can also run `make` to sync the environment and display the available targets. `make help` displays the same list on its own. `make lint` runs Flake8 and mypy with the assignment flags. `make lint-strict` runs mypy in strict mode after Flake8. `make debug ARGS='search "LoRA adapter" --k 5'` starts the CLI in `pdb`. `make clean` removes project caches.

### Data layout

| Data | Path used for evaluation | Path in the supplied local layout |
| --- | --- | --- |
| vLLM corpus | `data/raw/vllm-0.10.1/` | `vllm-0.10.1/` |
| Search questions | `data/datasets/UnansweredQuestions/` | `datasets_public/public/UnansweredQuestions/` |
| Reference answers and sources | `data/datasets/AnsweredQuestions/` | `datasets_public/public/AnsweredQuestions/` |
| SQLite index | `data/processed/index.sqlite3` | Same default |
| Batch search output | `data/output/search_results/<DatasetScope>/` | Passed with `--save_directory` |

The `index` command looks in `data/raw/` by default. If that directory is absent, it uses `vllm-0.10.1/` at the repository root. Both layouts produce source paths with the prefix `data/raw/vllm-0.10.1/` so they match the reference datasets. The supplied corpus, datasets, index, and generated outputs are ignored by Git.

### Example usage

Build the index and search for up to five excerpts.

```sh
uv run python -m src index --max_chunk_size 2000
uv run python -m src search "How do I load a LoRA adapter?" --k 5
```

`search` prints the result as JSON and saves it to `data/output/search_results/search.json`. Use `--save_path` to change that destination. Use `--corpus_path` to index a different corpus, and pass `--index_path` to the index and search commands to use a different database file.

To run both public benchmarks, use the questions from `UnansweredQuestions` and score the results with the matching files from `AnsweredQuestions`. Set `datasets=data/datasets` when using the evaluation layout.

```sh
datasets=datasets_public/public
output=data/output/search_results/UnansweredQuestions

for scope in docs code; do
    file="dataset_${scope}_public.json"
    uv run python -m src search_dataset \
        --dataset_path "$datasets/UnansweredQuestions/$file" \
        --k 5 --save_directory "$output"
    uv run python -m src evaluate \
        --student_search_results_path "$output/$file" \
        --dataset_path "$datasets/AnsweredQuestions/$file"
done
```

`search_dataset` uses the input filename for its output. Keep a separate output directory for each dataset scope because `AnsweredQuestions` and `UnansweredQuestions` use the same filenames. `evaluate` reports the available cutoffs among 1, 3, and 5 for this example. Pass `--k 5` to print only Recall@5.

### Generate answers with Qwen

Use `answer` to retrieve excerpts and answer one question. Use `answer_dataset` to reuse a saved batch of search results and write the answers to a separate directory.

```sh
uv run python -m src answer "How do I load a LoRA adapter?" --k 5

uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

The first generation run fetches the model from Hugging Face if the weights are absent from the local cache. The model runs locally on CPU and is loaded once per batch. The output keeps the search result's question IDs, ranked sources, and `k`, and adds an `answer` to every row. For a single query the default output is `data/output/search_results_and_answer/answer.json`. The batch command keeps the input filename.

### Check results with the Moulinette

With the assignment's `moulinette-ubuntu` executable at the repository root, run this command after the batch search. The first argument is the generated search result. The second is the matching reference dataset from `AnsweredQuestions`.

```sh
./moulinette-ubuntu evaluate_student_search_results \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    datasets_public/public/AnsweredQuestions/dataset_docs_public.json \
    --k 5 --max_context_length 2000
```

For the code benchmark, use `dataset_code_public.json` in both paths. Check `Student data is valid` and compare Recall@5 with the target for that dataset.

## System architecture

| Stage | Input | What it produces |
| --- | --- | --- |
| `src/indexing/` | Python, Markdown, and text files | A SQLite database with indexed text and source coordinates |
| `src/retrieval/` | A question or a dataset of questions, plus the index | Ranked source coordinates in JSON, with a separate command for local recall evaluation |
| `src/generation/` | A question and the retrieved excerpts | A local Qwen answer grounded in the excerpts |

The files directly under `src/` are shared by the pipeline.

- `__init__.py` defines the `src` package.
- `__main__.py` exposes the commands through Python Fire and delegates the work to the stage modules.
- `models.py` defines the Pydantic schemas for source locations, datasets, and search results.
- `sources.py` resolves corpus paths and reads an excerpt from its original file using the stored coordinates.

The chunking functions live in `src/indexing/chunking.py`. The recall calculation lives in `src/retrieval/evaluation.py`.

Each `MinimalSource` contains `file_path`, `first_character_index`, and `last_character_index`. The start is included and the end is excluded, just like `text[start:end]` in Python. For example, `[0, 3)` selects `bon` from `bonjour`. The index stores the text as well as the coordinates so that retrieval can rank chunks and still return exact citations.

Search output has two top-level fields. `k` is the number of sources requested, and `search_results` contains one row per question. Each row preserves `question_id` and `question` and provides up to `k` entries in `retrieved_sources`. Batch input has a `rag_questions` list, and the labeled version adds `answer` and `sources` to each question.

`src/generation/answering.py` reads the excerpts using their source coordinates. `src/generation/qwen.py` puts the question after the evidence and uses greedy decoding in non-thinking mode. The default budget is 2,048 tokens, including room for up to 96 answer tokens. When the top source is a Python file, Qwen first tries the highest-ranked evidence that fits a 1,024-token prompt. If it gives the configured “I could not find the answer” response, it retries with the remaining evidence that fits. Documentation-led questions use the full budget on the first pass. The output preserves all retrieved source coordinates.

## Chunking strategy

- **Markdown and text** use headings such as `# Setup` and `## Options` as section boundaries. The function walks the lines and counts their lengths, including line breaks, to keep the positions aligned with the original text. A document without recognized headings is treated as one section.
- **Python** uses `ast.parse` to locate top-level functions, classes, and their methods. The first decorator is included with its definition. The chunker converts line numbers to character positions and falls back to fixed-size chunks if parsing fails.
- **Size limit** applies to both strategies. `--max_chunk_size` accepts 1 to 2,000 characters and defaults to 2,000. Long sections are split into consecutive ranges. The final range ends at the section boundary, even if it is shorter than the limit. Fixed-size splits can fall inside a word or identifier.

## Retrieval method

SQLite FTS5 stores the chunks in a full-text index. Search extracts words from the question, converts them to lowercase, and removes duplicates. It combines those terms with `OR`, so an excerpt can qualify by matching any of them. For example, `load_lora_adapter` contributes the terms `load`, `lora`, and `adapter`, plus the phrase `"load lora adapter"`. FTS5 splits identifiers at underscores, so the phrase gives extra weight when their parts appear consecutively.

FTS5 ranks matches using BM25. Matching rare terms carries more weight, additional repetitions yield diminishing returns, and chunk length influences the score. In SQLite the better results sort first in ascending `rank` order. The database row ID breaks ties. [SQLite FTS5 documentation on BM25](https://www.sqlite.org/fts5.html#the_bm25_function)

Batch retrieval opens the index once in read-only mode. Each question gets its own ranked list, and input question order is preserved in the output. A query with no searchable terms or `k=0` returns an empty source list.

## Design decisions and challenges

| Challenge | Implementation |
| --- | --- |
| Match a citation to the exact characters in the reference data | Keep character positions from the original text and preserve the expected vLLM path prefix in both layouts. |
| Index prose and code with different structures | Use heading boundaries for prose and Python syntax for code, then apply the same size limit. |
| Reuse the index across executions | Store it as a single SQLite file. Build a temporary database and replace the previous index after the build succeeds. |
| Keep CLI output predictable | Validate JSON with Pydantic, preserve question IDs, and report unreadable inputs or invalid arguments as CLI errors. Long jobs show progress through `tqdm`. |
| Handle paraphrased questions | BM25 matches shared terms. Queries with little vocabulary in common with the target excerpt are harder to retrieve. This is a limitation of the current lexical baseline. |

## Performance analysis

The local `evaluate` command joins predictions and reference answers by question ID. For each question, it measures the fraction of labeled sources found in the first `k` results and averages that fraction over the evaluated questions. A source counts as found when the paths match exactly and the intersection over union (IoU) of the character ranges is strictly greater than 5%.

On 30 November 2026 the full public corpus produced **27,084 chunks in 8.27 seconds** with the default 2,000-character limit. A single top-10 batch of **200 questions took 9.50 seconds** on this machine. It contained the 199 public questions and one repeat. The assignment allows five minutes for indexing and 90 seconds for that search.

| Public dataset | Questions | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Assignment target at 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Documentation | 100 | 60.0% | 79.0% | **86.0%** | 87.0% | 80% |
| Code | 99 | 35.4% | 51.5% | **59.6%** | 65.7% | 50% |

The supplied Moulinette accepted the search outputs for both public datasets and reported the same scores as `evaluate` when retrieving up to ten sources. Adding identifier phrases improved code Recall@5 from 50.5% to 59.6% and documentation Recall@5 from 85.0% to 86.0%. These scores measure retrieval quality. Answer quality is assessed by checking generated answers against their excerpts.

The full top-10 documentation answer run took **1 h 59 min** on CPU. All **100** output rows preserved their question IDs and source rankings. Of six answers reviewed against the passages, the AWS Neuron build steps and VLM2Vec pooling flag were correct. The GPTQModel example was truncated. The LoRA endpoint, usage patterns and Marlin MoE architecture answers missed the requested facts. For LoRA, the first passage contained the correct endpoint. Qwen copied a tracing URL from the eighth passage.

## Resources

- The code and documentation this project searches. [vLLM 0.10.1 documentation](https://docs.vllm.ai/en/v0.10.1/)
- How a pair of character positions selects part of a string with `text[start:end]`. [Python tutorial on strings and slicing](https://docs.python.org/3/tutorial/introduction.html#text)
- The original paper on retrieval-augmented generation. [Lewis et al., Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
- Python's syntax tree API used by the code chunker. [Python `ast` documentation](https://docs.python.org/3/library/ast.html)
- Full-text search, tokenization, and BM25 ranking. [SQLite FTS5 documentation](https://www.sqlite.org/fts5.html)
- The reasoning behind BM25 and how it scores matching words. [Robertson and Zaragoza, The Probabilistic Relevance Framework](https://doi.org/10.1561/1500000019)
- Command-line argument parsing and environment management. [Python Fire guide](https://google.github.io/python-fire/guide/) · [uv documentation](https://docs.astral.sh/uv/)
- Dataset and output schemas. [Pydantic models](https://pydantic.dev/docs/validation/latest/concepts/models/)
- The model required for the generation stage. [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)

### Use of AI

Codex helped turn the assignment into a plan, set up the Makefile and CLI scaffold, and explain character offsets and chunking through small examples. It also helped implement and test the chunkers, SQLite index, retrieval commands, recall calculation, Qwen generation, and semantic retrieval. It helped organize the code into the three stage folders and draft this README.


## Bonuses

Each optional feature earns one point when it works on a CPU-only campus machine and can be demonstrated. Semantic retrieval is available. The other four sections describe planned work.

### Starting point

The current CLI builds a SQLite FTS5 index, retrieves excerpts with BM25, and generates answers with `Qwen/Qwen3-0.6B`. The public results validated by the Moulinette are **86.0% Recall@5 for documentation** and **59.6% for code**. Use those scores as the baseline for any change to retrieval. [Performance analysis](#performance-analysis)

In a four-row CPU check, `answer_dataset` returned the LoRA load endpoint, the value `1` for the ungrouped kernel call, and the correct polarity of `skip_sampler_cpu_output`. The fourth question had no evidence and received the configured fallback.

### 1. Semantic embeddings

**Goal** — Find excerpts whose meaning matches the question when they use different words.

- `src/indexing/embeddings.py` uses `sentence-transformers/all-MiniLM-L6-v2` on CPU and encodes chunks in batches as 384-dimensional vectors. Inputs are limited to 256 encoder tokens. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- SQLite stores one normalized vector per chunk. Search returns the same file path and character offsets used by BM25.
- `src/retrieval/semantic.py` encodes each question and ranks chunks by cosine similarity. `search`, `search_dataset`, and `answer` accept `--mode semantic`.

Build the bonus index and run a paraphrased vLLM question. The separate database path lets you keep using your existing BM25 index. MiniLM downloads on the first run when its weights are absent from the local cache.

```sh
uv run python -m src index --semantic --index_path data/processed/semantic.sqlite3
uv run python -m src search "How can I attach an adapter while the server is already running?" --mode semantic --k 5 --index_path data/processed/semantic.sqlite3
```

For a shorter CPU demo, add `--corpus_path vllm-0.10.1/docs/features` to the `index` command and use the local feature documentation as a subset. Use the full corpus for Recall@5 comparisons.

**Demo** — Show the returned `MinimalSource` coordinates. To compare Recall@5 with BM25, use `search_dataset` with `--mode semantic`, the same database path, and a separate `--save_directory`. Evaluate the resulting JSON with the same reference datasets.

### 2. Hybrid retrieval

**Goal** — Use BM25 for exact identifiers and semantic search for paraphrases in a single ranked list.

- Add the merge in `src/retrieval/hybrid.py`. Take candidates from both rankings and merge them by chunk ID with Reciprocal Rank Fusion. Each ranking contributes `1 / (c + rank)` to a chunk's score. A chunk found by both methods receives both contributions. [Reciprocal Rank Fusion paper](https://dl.acm.org/doi/10.1145/1571941.1572114)
- Let `run_search` select lexical, semantic, or hybrid retrieval. Keep BM25 as the default and return the same top-`k` JSON shape in every mode. Give equal scores a deterministic tie-break.
- Feed the hybrid results into the existing `answer` and `answer_dataset` flow so Qwen uses the selected excerpts.

**Demo** — Run BM25, semantic search, and hybrid search on the same public questions. Compare Recall@5 and batch time. Show one question with an exact identifier and one paraphrased question so the reviewer can see what each method contributes.

### 3. Incremental indexing

**Goal** — Update the chunks for files that changed between two indexing runs.

- Extend [`src/indexing/database.py`](src/indexing/database.py) with file fingerprints and index metadata. Compare the current corpus against the stored manifest to identify added, changed, and removed paths.
- Reuse `chunk_python` and `chunk_markdown` for added and changed files. Replace their chunk rows and any semantic vectors. Remove rows for deleted files. Apply the updates in one transaction so the chunks and vectors describe the same corpus.
- Record an index revision for cache invalidation. Report how many files were added, updated, and removed. Rebuild when settings such as the chunk size or encoder configuration change.

**Demo** — Use a small temporary corpus. Build its index, edit one file, and run the update. Show that one file was reprocessed, another file's chunks were reused, and a deleted file disappears from search results. Compare the final results with a clean rebuild of that corpus.

### 4. Caching

**Goal** — Reduce search startup time and speed up repeated questions.

- Add `src/retrieval/cache.py`. Cache the normalized query, `k`, retrieval mode, ranking settings, and index revision together with the resulting source coordinates. Keep question IDs and JSON formatting in `run_search`.
- Cache prepared index data for semantic search so a new process can load a ready-to-use vector matrix. Reuse the opened index and encoder within a batch or local API process. Measure the cost of opening the persisted SQLite index as the lexical reference.
- Use the index revision to reject stale entries after a full rebuild or incremental update. Set a size bound so stored queries cannot grow indefinitely.

**Demo** — Time a cold search and repeated queries. Show that the repeated query produces identical sources and that a corpus change invalidates the cached result. Measure index startup and query latency separately.

### 5. Local HTTP API

**Goal** — Search the corpus and generate a grounded answer through a local HTTP interface.

- Add a thin HTTP adapter in `src/api.py` and expose it through a `serve` command. Listen on `127.0.0.1` by default.
- Provide `POST /search` and `POST /answer` with a question and `k`. Validate requests with Pydantic. Reuse `run_search` and `run_generation` and return their existing result schemas.
- Let `run_generation` accept a shared, lazily loaded Qwen instance for the service. Serialize CPU inference so concurrent requests reuse that instance.

**Demo** — Send the LoRA endpoint question to both routes with `curl`. Show that the search route returns source coordinates and that the answer route includes Qwen's answer. Check one invalid request and confirm that it returns a clear HTTP error.

### Review checklist

- [x] Record the mandatory `index`, `search_dataset`, Moulinette, and real `answer_dataset` checks.
- [ ] Record CPU build time, search time, and Recall@5 for lexical, semantic, and hybrid modes on the same corpus.
- [ ] Use a temporary corpus for file changes and cache invalidation during the demo.
- [ ] Verify the CLI and HTTP JSON schemas stay compatible and run `make lint`.
- [ ] Document the working bonus commands and measured results in the README as each feature lands.
