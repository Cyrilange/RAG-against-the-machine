"""Split source files into chunks."""

import ast
import re
from collections.abc import Iterable

from ..models import MinimalSource

MAX_CHUNK_SIZE = 2000
MARKDOWN_HEADING = re.compile(r" {0,3}#{1,6}(?:[ \t\r\n]|$)")
LINE_BREAK = re.compile(r"\r\n|\r|\n")


def chunk_markdown(
    file_path: str,
    text: str,
    max_chunk_size: int = MAX_CHUNK_SIZE,
) -> list[MinimalSource]:
    """Split Markdown at headings and cap each chunk's length.

    Args:
        file_path: Path to store for each chunk.
        text: Original Markdown text.
        max_chunk_size: Maximum number of characters in each chunk.

    Returns:
        Source ranges in their original order.

    Raises:
        ValueError: If the maximum chunk size is outside the allowed range.
    """
    validate_chunk_size(max_chunk_size)
    section_ends: list[int] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        if offset > 0 and MARKDOWN_HEADING.match(line):
            section_ends.append(offset)
        offset += len(line)
    section_ends.append(offset)
    return _make_chunks(file_path, section_ends, max_chunk_size)


def chunk_python(
    file_path: str,
    text: str,
    max_chunk_size: int = MAX_CHUNK_SIZE,
) -> list[MinimalSource]:
    """Split Python at class, function, and method definitions.

    Args:
        file_path: Path to store for each chunk.
        text: Original Python source.
        max_chunk_size: Maximum number of characters in each chunk.

    Returns:
        Source ranges in order, with a fixed-size fallback for invalid syntax.
    """
    validate_chunk_size(max_chunk_size)
    try:
        module = ast.parse(text)
    except (SyntaxError, RecursionError):
        return _make_chunks(file_path, [len(text)], max_chunk_size)

    line_starts = [0, *(match.end() for match in LINE_BREAK.finditer(text))]
    section_ends: list[int] = []
    for node in module.body:
        if isinstance(node, ast.ClassDef):
            section_ends.append(line_starts[_first_line(node) - 1])
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    section_ends.append(line_starts[_first_line(member) - 1])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            section_ends.append(line_starts[_first_line(node) - 1])
    section_ends.append(len(text))
    return _make_chunks(file_path, section_ends, max_chunk_size)


def validate_chunk_size(max_chunk_size: int) -> None:
    """Raise ValueError for a size outside the supported range."""
    if type(max_chunk_size) is not int or not (
        1 <= max_chunk_size <= MAX_CHUNK_SIZE
    ):
        raise ValueError(
            f"max_chunk_size must be an integer between 1 and {MAX_CHUNK_SIZE}"
        )


def _first_line(
    node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
) -> int:
    """Return the first line of a definition, including its decorators."""
    decorator_lines = (decorator.lineno for decorator in node.decorator_list)
    return min(decorator_lines, default=node.lineno)


def _make_chunks(
    file_path: str,
    section_ends: Iterable[int],
    max_chunk_size: int,
) -> list[MinimalSource]:
    """Turn ordered section ends into source ranges of bounded length."""
    chunks: list[MinimalSource] = []
    section_start = 0
    for section_end in section_ends:
        for chunk_start in range(section_start, section_end, max_chunk_size):
            chunk_end = min(chunk_start + max_chunk_size, section_end)
            chunks.append(
                MinimalSource(
                    file_path=file_path,
                    first_character_index=chunk_start,
                    last_character_index=chunk_end,
                )
            )
        section_start = section_end

    return chunks
