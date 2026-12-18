"""BM25 ranking over an inverted index."""

from collections import Counter, defaultdict
from math import log
from tqdm import tqdm
from .models import Chunk
from .tokenizer import tokenize


class BM25:
    """Store postings and rank only documents matching query terms."""

    def __init__(self, chunks: list[Chunk]) -> None:
        """Build postings, lengths and inverse document frequencies."""
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths: list[int] = []
        for i, chunk in enumerate(tqdm(chunks, desc="Tokenizing")):
            tokens = tokenize(chunk.text + " " + (chunk.heading + " ") * 2
                              + " " + chunk.file_path)
            self.lengths.append(len(tokens))
            for term, count in Counter(tokens).items():
                self.postings[term].append((i, count))
        n = len(chunks)
        self.average = sum(self.lengths) / max(1, n) or 1.0
        self.idf = {term: log(1 + (n - len(items) + 0.5)
                             / (len(items) + 0.5))
                    for term, items in self.postings.items()}

    def rank(self, query: str) -> list[tuple[int, float]]:
        """Return matching chunk IDs ordered by BM25 score."""
        scores: dict[int, float] = defaultdict(float)
        k1, b = 1.5, 0.75
        for term in set(tokenize(query)):
            for i, freq in self.postings.get(term, []):
                norm = k1 * (1 - b + b * self.lengths[i] / self.average)
                scores[i] += self.idf[term] * freq * (k1 + 1) / (freq + norm)
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
