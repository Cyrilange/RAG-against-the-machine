"""Build and query the on-disk SQLite BM25 index."""

import re
import sqlite3
import sys
from collections.abc import Iterable, Iterator
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from tqdm import tqdm

from ..models import MinimalSource
from ..sources import LOCAL_VLLM_PATH, RAW_CORPUS_PATH, VLLM_SOURCE_PREFIX
from .chunking import (
    MAX_CHUNK_SIZE,
    chunk_markdown,
    chunk_python,
    validate_chunk_size,
)
from .embeddings import store_embeddings

DEFAULT_INDEX_PATH = Path("data/processed/index.sqlite3")
SOURCE_SUFFIXES = {".md", ".py", ".rst", ".txt"}
QUERY_TERM = re.compile(r"[^\W_]+")
QUERY_IDENTIFIER = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]*\b")


def build_index(
    corpus_path: Path,
    index_path: Path,
    max_chunk_size: int = MAX_CHUNK_SIZE,
    semantic: bool = False,
) -> int:
    """Write the corpus index and return the number of chunks it contains.

    Args:
        corpus_path: Directory with the files to index.
        index_path: Destination SQLite database.
        max_chunk_size: Maximum number of characters stored per chunk.
        semantic: Also store MiniLM vectors for semantic retrieval.

    Returns:
        Number of indexed chunks.
    """
    validate_chunk_size(max_chunk_size)
    source_root = corpus_path.absolute()
    if source_root.is_relative_to(Path.cwd()):
        source_root = source_root.relative_to(Path.cwd())
    if source_root == RAW_CORPUS_PATH and not corpus_path.exists():
        corpus_path = LOCAL_VLLM_PATH
        source_root = LOCAL_VLLM_PATH
    if source_root == LOCAL_VLLM_PATH:
        source_root = VLLM_SOURCE_PREFIX
    if not corpus_path.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_path}")

    files = sorted(_source_files(corpus_path))
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=index_path.parent) as temp_dir:
        staging_path = Path(temp_dir) / index_path.name
        with closing(sqlite3.connect(staging_path)) as connection, connection:
            connection.execute(
                """
                CREATE VIRTUAL TABLE chunks USING fts5(
                    content, file_path UNINDEXED,
                    start_offset UNINDEXED, end_offset UNINDEXED
                )
                """
            )
            cursor = connection.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?)",
                _chunk_rows(files, corpus_path, source_root, max_chunk_size),
            )
            count = cursor.rowcount
            if count <= 0:
                raise ValueError(f"No indexable text found in {corpus_path}")
            if semantic:
                store_embeddings(connection, count)

        staging_path.replace(index_path)
    return count


def search_index(
    index_path: Path, query: str, k: int = 5,
) -> list[MinimalSource]:
    """Read the top k sources for a query from an existing index."""
    if k < 0:
        raise ValueError("k must be zero or greater")
    if k == 0 or not QUERY_TERM.search(query):
        return []
    with closing(open_index(index_path)) as connection:
        return find_sources(connection, query, k)


def open_index(index_path: Path) -> sqlite3.Connection:
    """Open the existing index in read-only mode for a caller to close."""
    if not index_path.is_file():
        raise FileNotFoundError(f"Search index not found: {index_path}")
    index_uri = f"{index_path.absolute().as_uri()}?mode=ro"
    return sqlite3.connect(index_uri, uri=True)


def find_sources(
    connection: sqlite3.Connection, query: str, k: int,
) -> list[MinimalSource]:
    """Return the top k sources, reusing an open index connection."""
    if k < 0:
        raise ValueError("k must be zero or greater")
    if k == 0:
        return []
    match_query = _build_match_query(query)
    if not match_query:
        return []
    rows = connection.execute(
        """
        SELECT file_path, start_offset, end_offset FROM chunks
        WHERE chunks MATCH ? ORDER BY rank, rowid LIMIT ?
        """,
        (match_query, k),
    )
    return [
        MinimalSource(
            file_path=path,
            first_character_index=start,
            last_character_index=end,
        )
        for path, start, end in rows
    ]


def _build_match_query(query: str) -> str:
    """Match individual words and boost full identifier phrases."""
    normalized = query.lower()
    terms = QUERY_TERM.findall(normalized)
    for identifier in QUERY_IDENTIFIER.findall(normalized):
        # FTS5 splits identifiers on underscores, so match the token sequence.
        terms.append(" ".join(QUERY_TERM.findall(identifier)))
    unique_terms = dict.fromkeys(terms)
    return " OR ".join(f'"{term}"' for term in unique_terms if term)


def _source_files(corpus_path: Path) -> Iterator[Path]:
    """Find supported files, including those in a linked corpus directory."""
    for entry in corpus_path.iterdir():
        candidates: Iterable[Path]
        candidates = entry.rglob("*") if entry.is_dir() else (entry,)
        for path in candidates:
            if path.suffix.lower() in SOURCE_SUFFIXES and path.is_file():
                yield path


def _chunk_rows(
    files: list[Path],
    corpus_path: Path,
    source_root: Path,
    max_chunk_size: int,
) -> Iterator[tuple[str, str, int, int]]:
    """Read each file and yield its text chunks and source locations."""
    with tqdm(total=len(files), desc="Indexing", unit="file") as progress:
        for path in files:
            progress.update()
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as error:
                tqdm.write(f"Skipped {path}: {error}", file=sys.stderr)
                continue

            relative_path = path.relative_to(corpus_path)
            source_path = (source_root / relative_path).as_posix()
            if path.suffix.lower() == ".py":
                chunk_file = chunk_python
            else:
                chunk_file = chunk_markdown
            for source in chunk_file(source_path, text, max_chunk_size):
                start = source.first_character_index
                end = source.last_character_index
                yield text[start:end], source.file_path, start, end
