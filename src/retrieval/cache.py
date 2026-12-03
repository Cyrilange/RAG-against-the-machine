"""Persist a bounded cache of ranked source coordinates."""

import sqlite3
from pathlib import Path

from pydantic import TypeAdapter

from ..models import MinimalSource

SOURCE_LIST = TypeAdapter(list[MinimalSource])
CACHE_FORMAT = 1
MAX_ENTRIES = 1024


def index_revision(path: Path) -> tuple[int, ...]:
    """Identify an SQLite snapshot across rebuilds and updates."""
    stat = path.stat()
    return (
        stat.st_dev, stat.st_ino, stat.st_size,
        stat.st_mtime_ns, stat.st_ctime_ns,
    )


class SearchCache:
    """Store query results independently of the input question IDs."""

    def __init__(self, path: Path, index_path: Path) -> None:
        """Open a cache for the given index path."""
        if path.resolve() == index_path.resolve():
            raise ValueError("Cache and index paths must be different")
        path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path)
        self._pending: dict[str, list[MinimalSource]] = {}
        try:
            self._connection.execute(
                "CREATE TABLE IF NOT EXISTS ranked ("
                "id INTEGER PRIMARY KEY, cache_key TEXT UNIQUE, sources BLOB)",
            )
        except sqlite3.Error:
            self._connection.close()
            raise

    def close(self) -> None:
        """Close the cache connection."""
        self._connection.close()

    def get(self, key: str) -> list[MinimalSource] | None:
        """Return cached spans when the complete query key matches."""
        if key in self._pending:
            return self._pending[key]
        row = self._connection.execute(
            "SELECT sources FROM ranked WHERE cache_key = ?", (key,),
        ).fetchone()
        return SOURCE_LIST.validate_json(row[0]) if row else None

    def put(self, key: str, spans: list[MinimalSource]) -> None:
        """Buffer spans for one bounded, atomic commit per search."""
        self._pending[key] = spans
        if len(self._pending) > MAX_ENTRIES:
            del self._pending[next(iter(self._pending))]

    def flush(self) -> None:
        """Publish the new entries and evict the oldest inserts."""
        if not self._pending:
            return
        with self._connection:
            self._connection.executemany(
                "INSERT OR REPLACE INTO ranked (cache_key, sources) "
                "VALUES (?, ?)",
                ((key, SOURCE_LIST.dump_json(spans))
                 for key, spans in self._pending.items()),
            )
            self._connection.execute(
                "DELETE FROM ranked WHERE id IN (SELECT id FROM ranked "
                "ORDER BY id DESC LIMIT -1 OFFSET ?)", (MAX_ENTRIES,),
            )
        self._pending.clear()
