"""Run retrieval and write the ranked sources as JSON."""

from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel
from tqdm import tqdm

from ..indexing.database import QUERY_TERM, find_sources, open_index
from ..models import (
    MinimalSearchResults,
    StudentSearchResults,
    UnansweredQuestion,
)
from .semantic import SemanticRetriever

DEFAULT_SEARCH_PATH = Path("data/output/search_results/search.json")


def run_search(
    index_path: Path,
    questions: Sequence[UnansweredQuestion],
    k: int,
    show_progress: bool = False,
    mode: str = "lexical",
) -> StudentSearchResults:
    """Return ranked sources for each question, preserving the input order."""
    if mode not in ("lexical", "semantic"):
        raise ValueError("Search mode must be lexical or semantic")
    results = StudentSearchResults(search_results=[], k=k)
    if k == 0 or not any(
        QUERY_TERM.search(item.question) for item in questions
    ):
        results.search_results.extend(
            MinimalSearchResults(
                question_id=item.question_id,
                question=item.question,
                retrieved_sources=[],
            )
            for item in questions
        )
        return results

    with closing(open_index(index_path)) as connection:
        semantic = (
            SemanticRetriever(connection) if mode == "semantic" else None
        )
        with tqdm(
            total=len(questions), desc="Searching", unit="question",
            disable=not show_progress,
        ) as progress:
            for item in questions:
                if semantic is None:
                    sources = find_sources(connection, item.question, k)
                else:
                    sources = semantic.find_sources(item.question, k)
                results.search_results.append(
                    MinimalSearchResults(
                        question_id=item.question_id,
                        question=item.question,
                        retrieved_sources=sources,
                    )
                )
                progress.update()
    return results


def save_results(results: BaseModel, path: Path) -> None:
    """Write UTF-8 JSON and replace the destination once the write succeeds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        temporary_path = Path(temp_dir) / path.name
        temporary_path.write_text(
            results.model_dump_json(indent=2) + "\n", encoding="utf-8",
        )
        temporary_path.replace(path)
