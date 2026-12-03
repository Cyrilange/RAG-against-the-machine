"""Encode chunks with MiniLM and persist their vectors in SQLite."""

import sqlite3
from collections.abc import Sequence
from typing import TYPE_CHECKING

from tqdm import tqdm

if TYPE_CHECKING:
    from torch import Tensor

SEMANTIC_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSIONS = 384
ENCODER_TOKEN_LIMIT = 256
EMBEDDING_BATCH_SIZE = 16


class MiniLMEncoder:
    """Map text to unit-length vectors using a local CPU model."""

    def __init__(self) -> None:
        """Load the MiniLM tokenizer and model on first use."""
        from transformers import AutoModel, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(SEMANTIC_MODEL)
        self._model = AutoModel.from_pretrained(
            SEMANTIC_MODEL, use_safetensors=True,
        )
        self._model.eval()

    def encode(self, texts: Sequence[str]) -> "Tensor":
        """Average the non-padding token vectors and normalize each result."""
        import torch
        from torch.nn.functional import normalize

        tokens = self._tokenizer(
            list(texts), padding=True, truncation=True,
            max_length=ENCODER_TOKEN_LIMIT, return_tensors="pt",
        )
        with torch.inference_mode():
            hidden_states = self._model(**tokens).last_hidden_state
            mask = tokens.attention_mask.unsqueeze(-1)
            pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1)
            return normalize(pooled.float(), dim=1)


def store_embeddings(
    connection: sqlite3.Connection, chunk_count: int, after_rowid: int = 0,
) -> None:
    """Encode new rows in the caller's transaction."""
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS chunk_embeddings (
            chunk_id INTEGER PRIMARY KEY,
            vector BLOB NOT NULL
        )
        """
    )
    if not chunk_count:
        return
    encoder = MiniLMEncoder()
    chunks = connection.execute(
        "SELECT rowid, content FROM chunks WHERE rowid > ? ORDER BY rowid",
        (after_rowid,),
    )
    with tqdm(total=chunk_count, desc="Embedding", unit="chunk") as progress:
        while batch := chunks.fetchmany(EMBEDDING_BATCH_SIZE):
            chunk_ids, texts = zip(*batch)
            vectors = encoder.encode(texts)
            rows = (
                (chunk_id, vector.numpy().tobytes())
                for chunk_id, vector in zip(chunk_ids, vectors, strict=True)
            )
            connection.executemany(
                "INSERT INTO chunk_embeddings VALUES (?, ?)",
                rows,
            )
            progress.update(len(batch))
