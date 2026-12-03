"""Run retrieval and write the ranked sources as JSON."""

import json
from collections.abc import Sequence
from contextlib import ExitStack, closing
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel
from tqdm import tqdm

from ..indexing.database import QUERY_TERM, find_sources, open_index
from ..models import (
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults,
    UnansweredQuestion,
)
from .cache import CACHE_FORMAT, SearchCache, index_revision
from .hybrid import MIN_CANDIDATES, RRF_CONSTANT, fuse
from .semantic import SemanticRetriever

DEFAULT_SEARCH_PATH = Path("data/output/search_results/search.json")


@lru_cache(maxsize=1)
def _prepared_semantic(
    index_path: Path, revision: tuple[int, ...],
) -> SemanticRetriever:
    """Keep the prepared CPU index for one snapshot in a long-lived process."""
    with closing(open_index(index_path)) as connection:
        retriever = SemanticRetriever(connection)
    if revision != index_revision(index_path):
        raise ValueError("Index changed during startup. Retry.")
    return retriever


def run_search(
    index_path: Path,
    questions: Sequence[UnansweredQuestion],
    k: int,
    show_progress: bool = False,
    mode: str = "lexical",
    cache_path: Path | None = None,
) -> StudentSearchResults:
    """Return ranked sources for each question, preserving the input order."""
    if mode not in ("lexical", "semantic", "hybrid"):
        raise ValueError("Search mode must be lexical, semantic or hybrid")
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

    with ExitStack() as stack:
        cache = (
            stack.enter_context(closing(SearchCache(cache_path, index_path)))
            if cache_path is not None else None
        )
        revision = index_revision(index_path) if cache else None
        connection = None
        semantic = None
        resolved_path = str(index_path.resolve()) if cache else ""
        with tqdm(
            total=len(questions), desc="Searching", unit="question",
            disable=not show_progress,
        ) as progress:
            for item in questions:
                query = item.question
                key = ""
                sources: list[MinimalSource] | None = None
                if cache is not None:
                    key = json.dumps([
                        CACHE_FORMAT, resolved_path, revision, mode, k,
                        RRF_CONSTANT, MIN_CANDIDATES,
                        query.lower() if mode == "lexical" else query,
                    ])
                    sources = cache.get(key)
                if sources is None:
                    if connection is None:
                        connection = stack.enter_context(
                            closing(open_index(index_path)),
                        )
                        if mode != "lexical":
                            semantic = (
                                SemanticRetriever(connection)
                                if revision is None else _prepared_semantic(
                                    Path(resolved_path), revision,
                                )
                            )
                    if semantic is None:
                        sources = find_sources(connection, query, k)
                    elif mode == "semantic":
                        sources = semantic.find_sources(query, k)
                    else:
                        depth = max(MIN_CANDIDATES, k)
                        sources = fuse([
                            find_sources(connection, query, depth),
                            semantic.find_sources(query, depth),
                        ], k)
                    if cache is not None:
                        cache.put(key, sources)
                results.search_results.append(
                    MinimalSearchResults(
                        question_id=item.question_id,
                        question=item.question,
                        retrieved_sources=sources,
                    )
                )
                progress.update()
        if cache is not None:
            if revision != index_revision(index_path):
                raise ValueError("Index changed during search. Retry.")
            cache.flush()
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
