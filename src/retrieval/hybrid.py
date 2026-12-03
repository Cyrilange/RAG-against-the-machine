"""Combine independent rankings with reciprocal rank fusion."""

from collections.abc import Sequence

from ..models import MinimalSource

RRF_CONSTANT = 60
MIN_CANDIDATES = 20


def fuse(
    rankings: Sequence[Sequence[MinimalSource]], k: int,
) -> list[MinimalSource]:
    """Fuse candidates by exact source span with a deterministic tie-break."""
    scores: dict[tuple[str, int, int], float] = {}
    sources: dict[tuple[str, int, int], MinimalSource] = {}
    for ranking in rankings:
        seen: set[tuple[str, int, int]] = set()
        for rank, span in enumerate(ranking, start=1):
            key = (span.file_path, span.first_character_index,
                   span.last_character_index)
            if key in seen:
                continue
            seen.add(key)
            sources[key] = span
            scores[key] = scores.get(key, 0.0) + 1 / (RRF_CONSTANT + rank)

    ordered = sorted(scores, key=lambda key: (-scores[key], key))
    return [sources[key] for key in ordered[:k]]
