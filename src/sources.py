"""Read excerpts from source files."""

from pathlib import Path

from .models import MinimalSource

RAW_CORPUS_PATH = Path("data/raw")
LOCAL_VLLM_PATH = Path("vllm-0.10.1")
VLLM_SOURCE_PREFIX = RAW_CORPUS_PATH / LOCAL_VLLM_PATH


def read_excerpt(source: MinimalSource) -> str:
    """Read the characters covered by a source location."""
    path = Path(source.file_path)
    if path.is_relative_to(VLLM_SOURCE_PREFIX) and not path.exists():
        path = LOCAL_VLLM_PATH / path.relative_to(VLLM_SOURCE_PREFIX)
    text = path.read_text(encoding="utf-8")
    start = source.first_character_index
    end = source.last_character_index
    if not 0 <= start < end <= len(text):
        raise ValueError(f"Invalid source range {start}:{end} for {path}")
    return text[start:end]
