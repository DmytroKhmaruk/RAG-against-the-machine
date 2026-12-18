"""Structure-aware chunking with exact character offsets."""

import ast
import re
from collections.abc import Iterator
from .models import Chunk


def windows(text: str, start: int, end: int,
            size: int) -> Iterator[tuple[int, int]]:
    """Split long ranges, preferring newlines and overlapping windows."""
    overlap = min(250, size // 5)
    while start < end:
        stop = min(start + size, end)
        if stop < end:
            boundary = text.rfind("\n\n", start + size // 2, stop)
            if boundary < 0:
                boundary = text.rfind("\n", start + size // 2, stop)
            if boundary > start:
                stop = boundary + 1
        if text[start:stop].strip():
            yield start, stop
        if stop == end:
            break
        start = max(start + 1, stop - overlap)


def python_sections(text: str) -> list[tuple[int, str]]:
    """Find class and function boundaries using the AST."""
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    boundaries: dict[int, str] = {0: ""}
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return [(0, "")]
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            line = min([node.lineno] +
                       [d.lineno for d in node.decorator_list])
            boundaries[offsets[line - 1]] = node.name
    return sorted(boundaries.items())


def text_sections(text: str) -> list[tuple[int, str]]:
    """Identify Markdown headings as section boundaries."""
    boundaries: dict[int, str] = {0: ""}
    for match in re.finditer(r"^#{1,6}\s+(.+)$", text, re.M):
        boundaries[match.start()] = match.group(1).strip()
    return sorted(boundaries.items())


def chunk_file(path: str, text: str, size: int) -> list[Chunk]:
    """Split code by AST and prose by headings and paragraphs."""
    if not 1 <= size <= 2000:
        raise ValueError("max_chunk_size must be between 1 and 2000")
    sections = (python_sections(text) if path.endswith(".py")
                else text_sections(text))
    chunks: list[Chunk] = []
    for i, (start, heading) in enumerate(sections):
        end = sections[i + 1][0] if i + 1 < len(sections) else len(text)
        for a, b in windows(text, start, end, size):
            chunks.append(Chunk(file_path=path,
                                first_character_index=a,
                                last_character_index=b,
                                text=text[a:b], heading=heading))
    return chunks
