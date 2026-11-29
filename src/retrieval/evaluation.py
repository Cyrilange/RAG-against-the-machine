"""Compute retrieval recall using labeled character spans."""

from statistics import mean

from ..models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)

IOU_THRESHOLD = 0.05


def recall_at_k(
    predictions: StudentSearchResults, references: RagDataset, k: int,
) -> float:
    """Average the fraction of reference sources found for each question."""
    if not 0 <= k <= predictions.k:
        raise ValueError(f"k must be between 0 and {predictions.k}")
    retrieved_by_id = {
        row.question_id: row.retrieved_sources[:k]
        for row in predictions.search_results
    }
    if len(retrieved_by_id) != len(predictions.search_results):
        raise ValueError("Search results contain duplicate question IDs")

    recall: list[float] = []
    for question in references.rag_questions:
        if not isinstance(question, AnsweredQuestion):
            raise ValueError("Expected a dataset with answers and sources")
        if question.sources:
            retrieved = retrieved_by_id.get(question.question_id, [])
            found = sum(
                any(_matches(expected, candidate) for candidate in retrieved)
                for expected in question.sources
            )
            recall.append(found / len(question.sources))
    if not recall:
        raise ValueError("The reference dataset has no labeled sources")
    return mean(recall)


def _matches(expected: MinimalSource, candidate: MinimalSource) -> bool:
    """Check whether two sources in the same file overlap enough."""
    if expected.file_path != candidate.file_path:
        return False
    overlap = min(
        expected.last_character_index, candidate.last_character_index,
    ) - max(expected.first_character_index, candidate.first_character_index)
    span = max(
        expected.last_character_index, candidate.last_character_index,
    ) - min(expected.first_character_index, candidate.first_character_index)
    return overlap > 0 and overlap >= IOU_THRESHOLD * span
