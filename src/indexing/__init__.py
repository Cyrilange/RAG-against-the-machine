"""Split the corpus into chunks and store it in a searchable index."""

from .database import (
    DEFAULT_INDEX_PATH,
    QUERY_TERM,
    SOURCE_SUFFIXES,
    build_index,
    find_sources,
    open_index,
    search_index,
)

__all__ = [
    "DEFAULT_INDEX_PATH",
    "QUERY_TERM",
    "SOURCE_SUFFIXES",
    "build_index",
    "find_sources",
    "open_index",
    "search_index",
]
