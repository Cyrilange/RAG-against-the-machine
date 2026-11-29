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

`src/generation/answering.py` reads the excerpts using their source coordinates. `src/generation/qwen.py` formats the prompt and keeps as many ranked excerpts as fit in the token budget. The default budget is 2,048 tokens in total, including room for up to 96 answer tokens. Qwen runs in non-thinking mode and generates the answer text. Pydantic serializes the result to JSON.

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

The local `evaluate` command joins predictions and reference answers by question ID. For each question, it measures the fraction of labeled sources found in the first `k` results and averages that fraction over the evaluated questions. A source counts as found when the paths match exactly and the overlapping characters cover at least 5% of the combined span, using intersection over union (IoU).

With the supplied corpus and the default 2,000-character limit, one local run indexed **27,084 chunks in 4.3 seconds**. The two batch searches processed **199 questions in about 4.7 seconds** combined. The assignment allows up to five minutes to index the corpus and 90 seconds to search for 200 questions.

| Public dataset | Questions | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Assignment target at 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Documentation | 100 | 60.0% | 79.0% | **86.0%** | 87.0% | 80% |
| Code | 99 | 35.4% | 51.5% | **59.6%** | 65.7% | 50% |

The supplied Moulinette accepted the search outputs for both public datasets and reported the same scores as `evaluate` when retrieving up to ten sources. Adding identifier phrases improved code Recall@5 from 50.5% to 59.6% and documentation Recall@5 from 85.0% to 86.0%. These scores measure retrieval quality. Answer quality is assessed by checking generated answers against their excerpts.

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

Codex helped turn the assignment into a plan, set up the Makefile and CLI scaffold, and explain character offsets and chunking through small examples. It also helped implement and test the chunkers, SQLite index, retrieval commands, and recall calculation, reorganize the code into the three stage folders, and draft this README.
