"""Load a trusted local index and retrieve source locations."""

import pickle
from pathlib import Path
from .models import MinimalSource


class Retriever:
    """Search an index without loading the language model."""

    def __init__(self, index_directory: str) -> None:
        """Load an index created locally by the index command."""
        with (Path(index_directory) / "index.pkl").open("rb") as handle:
            self.chunks, self.index = pickle.load(handle)

    def search(self, query: str, k: int) -> list[MinimalSource]:
        """Return ranked source spans, suppressing near duplicates."""
        if k <= 0 or not query.strip():
            return []
        results: list[MinimalSource] = []
        for i, _ in self.index.rank(query):
            chunk = self.chunks[i]
            source = MinimalSource(file_path=chunk.file_path,
                                   first_character_index=(
                                       chunk.first_character_index),
                                   last_character_index=(
                                       chunk.last_character_index))
            if any(self.redundant(source, old) for old in results):
                continue
            results.append(source)
            if len(results) >= k:
                break
        return results

    @staticmethod
    def redundant(a: MinimalSource, b: MinimalSource) -> bool:
        """Identify heavily overlapping spans in the same file."""
        if a.file_path != b.file_path:
            return False
        overlap = min(a.last_character_index, b.last_character_index) - max(
            a.first_character_index, b.first_character_index)
        shortest = min(a.last_character_index - a.first_character_index,
                       b.last_character_index - b.first_character_index)
        return shortest > 0 and overlap / shortest > 0.7
