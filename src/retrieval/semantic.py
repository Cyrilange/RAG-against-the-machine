"""Rank indexed chunks by the cosine similarity of their embeddings."""

import sqlite3

from ..indexing.database import QUERY_TERM
from ..indexing.embeddings import EMBEDDING_DIMENSIONS, MiniLMEncoder
from ..models import MinimalSource


class SemanticRetriever:
    """Load vectors and one MiniLM encoder for a batch of queries."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        """Load vectors and their source locations from a semantic index."""
        table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'chunk_embeddings'",
        ).fetchone()
        if table is None:
            raise ValueError("Build the semantic index with index --semantic")

        import torch

        locations: list[tuple[str, int, int]] = []
        data = bytearray()
        rows = connection.execute(
            """
            SELECT chunks.file_path, chunks.start_offset, chunks.end_offset,
                   chunk_embeddings.vector
            FROM chunk_embeddings
            JOIN chunks ON chunks.rowid = chunk_embeddings.chunk_id
            ORDER BY chunk_embeddings.chunk_id
            """
        )
        for path, start, end, vector in rows:
            locations.append((path, start, end))
            data.extend(vector)
        vector_size = EMBEDDING_DIMENSIONS * 4
        if not locations or len(data) != vector_size * len(locations):
            raise ValueError("Invalid semantic index. Run index --semantic")

        self._locations = locations
        self._vectors = torch.frombuffer(data, dtype=torch.float32).reshape(
            -1, EMBEDDING_DIMENSIONS,
        )
        self._encoder = MiniLMEncoder()

    def find_sources(self, query: str, k: int) -> list[MinimalSource]:
        """Return source spans for the most similar chunks."""
        if k < 0:
            raise ValueError("k must be zero or greater")
        if k == 0 or not QUERY_TERM.search(query):
            return []
        vector = self._encoder.encode([query])[0]
        scores = self._vectors.mv(vector)
        indices = scores.argsort(descending=True, stable=True)[:k].tolist()
        return [
            MinimalSource(
                file_path=path,
                first_character_index=start,
                last_character_index=end,
            )
            for path, start, end in (self._locations[i] for i in indices)
        ]
