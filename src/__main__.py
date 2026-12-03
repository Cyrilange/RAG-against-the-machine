"""Entry point for the RAG command-line interface."""

import sqlite3
import sys
from pathlib import Path

import fire

from .generation.answering import DEFAULT_ANSWER_PATH, run_generation
from .generation.qwen import (
    DEFAULT_CONTEXT_TOKENS, DEFAULT_MODEL, DEFAULT_NEW_TOKENS,
)
from .indexing.chunking import MAX_CHUNK_SIZE
from .indexing.database import DEFAULT_INDEX_PATH, build_index
from .models import RagDataset, StudentSearchResults, UnansweredQuestion
from .retrieval.evaluation import recall_at_k
from .retrieval.search import DEFAULT_SEARCH_PATH, run_search, save_results
from .sources import RAW_CORPUS_PATH

COMMAND_ERRORS = (
    OSError, OverflowError, TypeError, ValueError, sqlite3.Error,
    ImportError, RuntimeError,
)


def index(
    max_chunk_size: int = MAX_CHUNK_SIZE,
    corpus_path: str = str(RAW_CORPUS_PATH),
    index_path: str = str(DEFAULT_INDEX_PATH),
    semantic: bool = False,
    incremental: bool = False,
) -> str:
    """Build a BM25 index with optional MiniLM vectors."""
    try:
        count = build_index(
            Path(corpus_path), Path(index_path), max_chunk_size, semantic,
            incremental,
        )
    except COMMAND_ERRORS as error:
        raise SystemExit(f"Indexing failed: {error}") from None
    details = " with embeddings" if semantic else ""
    return f"Indexed {count} chunks{details} in {index_path}."


def search(
    query: str,
    k: int = 5,
    index_path: str = str(DEFAULT_INDEX_PATH),
    save_path: str = str(DEFAULT_SEARCH_PATH),
    mode: str = "lexical",
    cache_path: str | None = None,
) -> str:
    """Find and save the top k sources for a single question."""
    try:
        question = UnansweredQuestion(question=str(query))
        results = run_search(
            Path(index_path), [question], k, mode=mode,
            cache_path=Path(cache_path) if cache_path else None,
        )
        save_results(results, Path(save_path))
    except COMMAND_ERRORS as error:
        raise SystemExit(f"Search failed: {error}") from None
    return results.model_dump_json(indent=2)


def search_dataset(
    dataset_path: str,
    k: int,
    save_directory: str,
    index_path: str = str(DEFAULT_INDEX_PATH),
    mode: str = "lexical",
    cache_path: str | None = None,
) -> str:
    """Find and save the top k sources for every question in a dataset."""
    try:
        path = Path(dataset_path)
        output = Path(save_directory) / path.name
        if output.resolve() == path.resolve():
            raise ValueError("Choose an output directory outside the dataset")
        dataset = RagDataset.model_validate_json(path.read_bytes())
        results = run_search(
            Path(index_path), dataset.rag_questions, k, show_progress=True,
            mode=mode, cache_path=Path(cache_path) if cache_path else None,
        )
        save_results(results, output)
    except COMMAND_ERRORS as error:
        raise SystemExit(f"Dataset search failed: {error}") from None
    return f"Saved {len(results.search_results)} results to {output}."


def evaluate(
    student_search_results_path: str,
    dataset_path: str,
    k: int | None = None,
) -> str:
    """Compare saved search results with the labeled source locations."""
    try:
        predictions = StudentSearchResults.model_validate_json(
            Path(student_search_results_path).read_bytes(),
        )
        references = RagDataset.model_validate_json(
            Path(dataset_path).read_bytes(),
        )
        if k is None:
            cutoffs = [n for n in (1, 3, 5, 10) if n < predictions.k]
            cutoffs.append(predictions.k)
        else:
            cutoffs = [k]
        return "\n".join(
            f"Recall@{n}: {recall_at_k(predictions, references, n):.3f}"
            for n in cutoffs
        )
    except COMMAND_ERRORS as error:
        raise SystemExit(f"Evaluation failed: {error}") from None


def answer(
    query: str,
    k: int = 5,
    index_path: str = str(DEFAULT_INDEX_PATH),
    save_path: str = str(DEFAULT_ANSWER_PATH),
    model_name: str = DEFAULT_MODEL,
    max_context_tokens: int = DEFAULT_CONTEXT_TOKENS,
    max_new_tokens: int = DEFAULT_NEW_TOKENS,
    mode: str = "lexical",
    cache_path: str | None = None,
) -> str:
    """Retrieve evidence and generate an answer to a single question."""
    try:
        question = UnansweredQuestion(question=str(query))
        search_results = run_search(
            Path(index_path), [question], k, mode=mode,
            cache_path=Path(cache_path) if cache_path else None,
        )
        answers = run_generation(
            search_results, model_name, max_context_tokens, max_new_tokens,
            show_progress=True,
        )
        save_results(answers, Path(save_path))
    except COMMAND_ERRORS as error:
        raise SystemExit(f"Answer generation failed: {error}") from None
    return answers.model_dump_json(indent=2)


def answer_dataset(
    student_search_results_path: str,
    save_directory: str,
    model_name: str = DEFAULT_MODEL,
    max_context_tokens: int = DEFAULT_CONTEXT_TOKENS,
    max_new_tokens: int = DEFAULT_NEW_TOKENS,
) -> str:
    """Generate and save answers for a previous batch of ranked results."""
    try:
        path = Path(student_search_results_path)
        output = Path(save_directory) / path.name
        if output.resolve() == path.resolve():
            raise ValueError("Choose a different directory for the answers")
        search_results = StudentSearchResults.model_validate_json(
            path.read_bytes(),
        )
        answers = run_generation(
            search_results, model_name, max_context_tokens, max_new_tokens,
            show_progress=True,
        )
        save_results(answers, output)
    except COMMAND_ERRORS as error:
        raise SystemExit(f"Dataset generation failed: {error}") from None
    return f"Saved {len(answers.search_results)} answers to {output}."


def serve(
    port: int = 8000,
    index_path: str = str(DEFAULT_INDEX_PATH),
    model_name: str = DEFAULT_MODEL,
    mode: str = "lexical",
    cache_path: str | None = None,
) -> None:
    """Serve the search and answer API on localhost."""
    from .api import serve_local

    try:
        serve_local(
            port, Path(index_path), model_name, mode,
            Path(cache_path) if cache_path else None,
        )
    except COMMAND_ERRORS as error:
        raise SystemExit(f"API failed: {error}") from None


def main() -> None:
    """Run the Python Fire command-line interface."""
    commands = {
        "index": index,
        "search": search,
        "search_dataset": search_dataset,
        "evaluate": evaluate,
        "answer": answer,
        "answer_dataset": answer_dataset,
        "serve": serve,
    }
    if len(sys.argv) == 1:
        print("Usage: uv run python -m src <command> [options]")
        print("       make run ARGS='<command> [options]'")
        print(f"\nCommands: {', '.join(commands)}")
        return

    fire.Fire(commands)


if __name__ == "__main__":
    main()
