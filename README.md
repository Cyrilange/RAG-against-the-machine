*This project has been created as part of the 42 curriculum by csalamit.*

# RAG against the machine

## Description

Ask a question about vLLM 0.10.1 and the project returns the relevant
passages or uses them to generate an answer. This approach is called
retrieval-augmented generation (RAG). Here, vLLM's code and documentation
are the source material, SQLite finds the passages, and Qwen3-0.6B writes
the answer on CPU.

For example, ask how to load a LoRA adapter at runtime. LoRA (Low-Rank
Adaptation) adapts a model by training a small set of extra weights while
keeping the base weights fixed. vLLM can load one of these adapters while its
server runs. This project finds the documentation for that operation,
`POST /v1/load_lora_adapter`, and uses it to answer the question.
[LoRA in the supplied vLLM documentation](vllm-0.10.1/docs/features/lora.md)

```mermaid
flowchart TD
    A["vLLM code and documentation"] --> B["1. Split and index the files"]
    B --> C["2. Find the best excerpts"]
    Q["Your question"] --> C
    C --> D["3. Write an answer with Qwen"]
    D --> E["Answer based on the excerpts"]
```

## Instructions

Run the commands from the repository root with Python 3.10 or later, SQLite
with FTS5, `uv`, and GNU Make. Use the corpus, public datasets, and Moulinette
supplied with the assignment.

| Input | Where to put it |
| --- | --- |
| vLLM corpus | `data/raw/vllm-0.10.1/` or `vllm-0.10.1/` |
| Public datasets | `data/datasets/UnansweredQuestions/` and `data/datasets/AnsweredQuestions/` |
| Moulinette | Executable `./moulinette-ubuntu`, or set `MOULINETTE` to its path |

If your datasets are extracted under `datasets_public/public/`, pass
`DATASETS=datasets_public/public` to the Make command or `eval.sh`. With
either corpus layout, results use the `data/raw/vllm-0.10.1/` prefix so
their paths match the reference spans. Keep the supplied data, model weights,
indices, and generated outputs out of the submission.

### Quick start

```sh
make install
make correction GENERATION=0
```

This runs lint and doctests and builds the lexical index. The Moulinette is
the assignment's grader. It checks the output format and compares retrieved
passages with the reference passages. Expect `Student data is valid: True` in
both Moulinette logs and Recall@5 of at least **80% for docs** and **50% for
code**. Results and logs are under `data/output/correction/`. The Make
targets use `data/processed/correction.sqlite3`.

### Generation and the full walkthrough

```sh
make test-answer                    # Generate one answer after indexing
make correction                     # Include all 100 docs answers
./eval.sh                           # Run individual checks and bonuses with 10-second pauses
./eval.sh --no-generation           # Skip Qwen generation
./eval.sh --no-install --no-generation --no-bonus --delay 0  # Run the quick checks
```

The full docs batch took about two hours on CPU in a previous run. For an
offline run with cached weights, use
`make correction HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`. Set `HF_HOME` to
choose a cache, or pass `MODEL=/path/to/Qwen3-0.6B` to use a local model
directory. Make can use the project cache at `data/processed/huggingface/`
when the configured cache is unavailable. Model loading can fetch missing
files when online.

### Individual checks

Run `make test-index` first. Run the batch search for the relevant scope
before its evaluation, Moulinette check, or generation step.

| Command | What it checks |
| --- | --- |
| `make lint` | Flake8 and the required mypy checks. |
| `make lint-strict` | Flake8 and strict mypy. |
| `make test-doctest` | Recall overlap boundary regression. |
| `make test-index` | Build the lexical index with a 2,000-character cap and check the five-minute limit. |
| `make test-search` | Retrieve five ranked excerpts for the LoRA question. |
| `make test-search-docs` | Retrieve top 10 results for public docs questions. |
| `make test-search-code` | Retrieve top 10 results for public code questions. |
| `make test-evaluate-docs` | Compute local Recall@5 for documentation. |
| `make test-evaluate-code` | Compute local Recall@5 for code. |
| `make test-moulinette-docs` | Validate the docs output and require Recall@5 ≥ 80%. |
| `make test-moulinette-code` | Validate the code output and require Recall@5 ≥ 50%. |
| `make test-performance` | Check the 90-second limit for search on 200 questions. |
| `make test-edge-cases` | Exercise an empty result and a no-evidence answer. |
| `make test-answer` | Generate one Qwen answer. The LoRA excerpt supports `/v1/load_lora_adapter`. |
| `make test-answer-docs` | Generate the full documentation batch. Review the answers against their excerpts. |

### CLI example

```sh
uv run python -m src index --max_chunk_size 2000
uv run python -m src search "What HTTP endpoint loads a LoRA adapter at runtime?" --k 5
```

The direct CLI uses `data/processed/index.sqlite3` by default. Search prints
JSON and writes it to `data/output/search_results/search.json`. Use
`--index_path`, `--corpus_path` or `--save_path` to change those paths.
For batch runs, use `UnansweredQuestions` as search input and the matching
`AnsweredQuestions` file for scoring. Keep their output directories separate
because both scopes reuse the same filenames. Pass the exported top-k value
to the Moulinette. The Make workflow exports top 10 and checks Recall@5.

### Recode during evaluation

The evaluation guidelines may ask you to make a small live change to check
your understanding of the project. You can use your usual development
environment. Follow the scope and time limit given by the evaluator. You may
be asked to adjust a function, a CLI message or a data structure.

Explain the affected code path and verify your change with `make lint` and
the relevant test above. For example, use `make test-doctest` for the recall
boundary or `make test-search` for search behavior.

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

`src/generation/answering.py` reads the excerpts using their source coordinates. `src/generation/qwen.py` puts the question after the evidence and uses greedy decoding in non-thinking mode. The default budget is 2,048 tokens, including room for up to 96 answer tokens. When the top source is a Python file, Qwen first tries the highest-ranked evidence that fits a 1,024-token prompt. If it gives the configured “I could not find the answer” response, it retries with the larger selection of evidence. Documentation-led questions use the full budget on the first pass. The output preserves all retrieved source coordinates.

## Chunking strategy

- **Markdown and text** use headings such as `# Setup` and `## Options` as section boundaries. The function walks the lines and counts their lengths, including line breaks, to keep the positions aligned with the original text. A document without recognized headings is treated as one section.
- **Python** uses `ast.parse` to locate top-level functions, classes, and their methods. The first decorator is included with its definition. The chunker converts line numbers to character positions and falls back to fixed-size chunks if parsing fails.
- **Size limit** applies to both strategies. `--max_chunk_size` accepts 1 to 2,000 characters and defaults to 2,000. Long sections are split into consecutive ranges. The final range ends at the section boundary, even if it is shorter than the limit. Fixed-size splits can fall inside a word or identifier.

## Retrieval method

**BM25** is a scoring method for text search. It ranks chunks higher when they
contain important terms in the question. Rare terms count more, repetitions
have diminishing returns, and the score accounts for chunk length.

We chose BM25 because questions about a codebase often quote function names,
flags, configuration keys or API endpoints. Matching those literals is useful,
and SQLite FTS5 gives us a fast CPU search path with no model load. A question
phrased in very different words can still miss a relevant passage. The MiniLM
and hybrid bonuses address that case.

The query builder lowercases and deduplicates words, joins them with `OR`,
and adds a phrase for identifiers. For example, `load_lora_adapter` supplies
the individual words plus the phrase `"load lora adapter"`. The phrase helps
rank passages that mention the full identifier. SQLite orders matches by
ascending rank, with the row ID as a tie-break.
[SQLite FTS5 and BM25](https://www.sqlite.org/fts5.html#the_bm25_function)

Batch retrieval uses a read-only index connection and preserves input order.
Questions with no searchable terms and requests with `k=0` return no sources.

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

The 30 November top-10 documentation answer run took **1 h 59 min** on CPU.
All **100** rows preserved their question IDs and source rankings. Of six
answers reviewed, the AWS Neuron build steps and VLM2Vec pooling flag were
correct. The GPTQModel example was truncated. The LoRA endpoint, usage
patterns and Marlin MoE answers missed the requested facts. In a later
top-5 check, Qwen returned the correct LoRA endpoint from the retrieved
excerpts.

## Bonuses

The five optional demos run separately from the required lexical workflow.

| Bonus | How it works | How to try it |
| --- | --- | --- |
| Semantic embeddings | CPU MiniLM encodes chunks and questions into 384-dimensional vectors. Search uses cosine similarity to find passages with similar meaning. | `make test-semantic-index`, then `make test-semantic` |
| Hybrid retrieval | Reciprocal Rank Fusion merges the BM25 and MiniLM ranks for matching source spans. It requests at least 20 candidates per ranker and uses a rank constant of 60. | `make test-hybrid` with the semantic index |
| Incremental indexing | File digests identify changes. Updates replace changed chunks and vectors, remove deleted files, and reuse unchanged rows. | `make test-incremental` |
| Caching | A bounded cache stores rankings across runs. Its key includes the index snapshot, query, mode, and ranking settings. A long-running process can also reuse the prepared semantic index. | `make test-cache` |
| Local HTTP API | The loopback server exposes `/search` and `/answer` using the CLI's JSON schemas. It serves requests serially and loads Qwen lazily. | `make serve-local`, then `make test-api-search`, `make test-api-answer`, or `make test-api-invalid` in a second terminal |

MiniLM uses `sentence-transformers/all-MiniLM-L6-v2` and caps inputs at 256
tokens. Its separate index defaults to `data/processed/semantic.sqlite3`.
[MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

### Retrieval comparison

On 3 December 2026 the Moulinette accepted the top-10 outputs for all three
modes. This run used 27,079 chunks. Lexical search remains the default.

| Mode | Docs Recall@5 | Code Recall@5 | Docs batch | Code batch |
| --- | ---: | ---: | ---: | ---: |
| Lexical | 86.0% | 59.6% | 2.70 s | 3.17 s |
| Semantic | 61.0% | 36.4% | 5.16 s | 4.94 s |
| Hybrid | 82.0% | 59.6% | 7.56 s | 8.28 s |

The lexical build took 4.47 s. The separate MiniLM build took 884 s with four
PyTorch CPU threads; short model demos also ran during part of that build.

## Recall overlap regression

Run `make test-doctest` to check the exact match boundary. The local evaluator
and the supplied Moulinette count 4% and 5% overlap as misses and 6% as a hit.

```pycon
>>> from src.models import MinimalSource
>>> from src.retrieval.evaluation import _matches
>>> reference = MinimalSource(
...     file_path="example.py", first_character_index=0, last_character_index=100,
... )
>>> candidates = [
...     reference.model_copy(update={"last_character_index": end})
...     for end in (4, 5, 6)
... ]
>>> [_matches(reference, candidate) for candidate in candidates]
[False, False, True]

```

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

Codex helped turn the assignment into a plan, set up the Makefile and CLI scaffold, and explain character offsets and chunking through small examples. It also helped implement and test the chunkers, SQLite index, retrieval commands, recall calculation, Qwen generation, and semantic retrieval. It also helped implement the bonus modes, write the evaluation commands, and draft this README.
