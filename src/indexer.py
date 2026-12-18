"""Build and persist the searchable corpus."""

import pickle
from pathlib import Path
from tqdm import tqdm
from .bm25 import BM25
from .chunker import chunk_file
from .models import Chunk


def build_index(raw_directory: str, index_directory: str,
                max_chunk_size: int) -> int:
    """Read useful text files and save a local BM25 index."""
    if not 1 <= max_chunk_size <= 2000:
        raise ValueError("max_chunk_size must be between 1 and 2000")
    root = Path(raw_directory)
    if not root.is_dir():
        raise ValueError(f"Corpus not found: {root}")
    files = sorted(p for p in root.rglob("*") if p.is_file()
                   and p.suffix.lower() in {".py", ".md", ".rst", ".txt"}
                   and not any(part.startswith(".") for part in
                               p.relative_to(root).parts))
    chunks: list[Chunk] = []
    for path in tqdm(files, desc="Chunking"):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            tqdm.write(f"Skipping {path}: {error}")
            continue
        relative = path.resolve().relative_to(Path.cwd().resolve())
        chunks.extend(chunk_file(relative.as_posix(), text, max_chunk_size))
    if not chunks:
        raise ValueError("No indexable content found")
    index = BM25(chunks)
    target = Path(index_directory)
    target.mkdir(parents=True, exist_ok=True)
    with (target / "index.pkl").open("wb") as handle:
        pickle.dump((chunks, index), handle)
    return len(chunks)
