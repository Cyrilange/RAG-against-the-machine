"""Turn ranked search results into answers with source locations."""

from collections.abc import Callable
from pathlib import Path

from tqdm import tqdm

from ..models import (
    MinimalAnswer,
    MinimalSearchResults,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from ..sources import read_excerpt
from .qwen import (
    DEFAULT_CONTEXT_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_NEW_TOKENS,
    NO_ANSWER,
    QwenGenerator,
)

DEFAULT_ANSWER_PATH = Path("data/output/search_results_and_answer/answer.json")


def run_generation(
    results: StudentSearchResults,
    model_name: str = DEFAULT_MODEL,
    max_context_tokens: int = DEFAULT_CONTEXT_TOKENS,
    max_new_tokens: int = DEFAULT_NEW_TOKENS,
    show_progress: bool = False,
    *,
    generator_factory: Callable[[], QwenGenerator] | None = None,
) -> StudentSearchResultsAndAnswer:
    """Generate one answer per search result, preserving order and sources."""
    if not 0 < max_new_tokens < max_context_tokens:
        raise ValueError("Expected 0 < max_new_tokens < max_context_tokens")

    answers: list[MinimalAnswer] = []
    generator: QwenGenerator | None = None
    with tqdm(
        total=len(results.search_results), desc="Answering", unit="question",
        disable=not show_progress,
    ) as progress:
        for result in results.search_results:
            excerpts = (
                _read_excerpts(result) if result.question.strip() else []
            )
            answer = NO_ANSWER
            if excerpts:
                if generator is None:
                    generator = (
                        generator_factory() if generator_factory
                        else QwenGenerator(
                            model_name, max_context_tokens, max_new_tokens,
                        )
                    )
                first_path = Path(result.retrieved_sources[0].file_path)
                answer = generator.answer(
                    result.question, excerpts,
                    primary_source_is_code=first_path.suffix.lower() == ".py",
                )
            answers.append(MinimalAnswer(
                question_id=result.question_id,
                question=result.question,
                retrieved_sources=result.retrieved_sources,
                answer=answer,
            ))
            progress.update()
    return StudentSearchResultsAndAnswer(search_results=answers, k=results.k)


def _read_excerpts(result: MinimalSearchResults) -> list[str]:
    """Read and label the nonempty excerpts in their original rank order."""
    excerpts: list[str] = []
    for source in result.retrieved_sources:
        text = read_excerpt(source)
        if text.strip():
            excerpts.append(f"Source: {source.file_path}\n{text}")
    return excerpts
