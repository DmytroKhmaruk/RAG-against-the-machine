"""Independent retrieval metrics; does not invoke moulinette."""

from .models import (AnsweredQuestion, MinimalSource, RagDataset,
                     StudentSearchResults)


def iou(a: MinimalSource, b: MinimalSource) -> float:
    """Calculate intersection over union of two source spans."""
    if a.file_path != b.file_path:
        return 0.0
    intersection = max(0, min(a.last_character_index, b.last_character_index)
                       - max(a.first_character_index,
                             b.first_character_index))
    union = (a.last_character_index - a.first_character_index
             + b.last_character_index - b.first_character_index
             - intersection)
    return intersection / union if union else 0.0


def recall(results: StudentSearchResults, dataset: RagDataset,
           k: int) -> float:
    """Average per-question recall over reference questions with sources."""
    lookup = {item.question_id: item.retrieved_sources
              for item in results.search_results}
    scores: list[float] = []
    for question in dataset.rag_questions:
        if not isinstance(question, AnsweredQuestion) or not question.sources:
            continue
        retrieved = lookup.get(question.question_id, [])[:k]
        found = sum(any(iou(gold, hit) >= 0.05 for hit in retrieved)
                    for gold in question.sources)
        scores.append(found / len(question.sources))
    return sum(scores) / len(scores) if scores else 0.0
