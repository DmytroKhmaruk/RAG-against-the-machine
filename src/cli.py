"""The six commands required by the subject."""

from pathlib import Path
from pydantic import BaseModel
from tqdm import tqdm
from .evaluator import recall
from .generator import Generator
from .indexer import build_index
from .models import (MinimalAnswer, MinimalSearchResults, RagDataset,
                     StudentSearchResults, StudentSearchResultsAndAnswer,
                     UnansweredQuestion)
from .retriever import Retriever


def save(model: BaseModel, directory: str, filename: str) -> None:
    """Write validated JSON to the selected directory."""
    path = Path(directory) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(model.model_dump_json(indent=2), encoding="utf-8")
    print(f"Saved: {path}")


class CLI:
    """Public command-line interface."""

    def index(self, max_chunk_size: int = 2000,
              raw_directory: str = "data/raw",
              index_directory: str = "data/processed") -> None:
        """Build the index."""
        count = build_index(raw_directory, index_directory, max_chunk_size)
        print(f"Ingestion complete: {count} chunks in {index_directory}")

    def search(self, query: str, k: int = 5,
               index_directory: str = "data/processed",
               save_directory: str = "data/output/search_results") -> None:
        """Search for one question and write JSON."""
        q = UnansweredQuestion(question=query)
        hits = Retriever(index_directory).search(query, k) if k > 0 else []
        result = MinimalSearchResults(question_id=q.question_id,
                                      question=query, retrieved_sources=hits)
        output = StudentSearchResults(search_results=[result], k=max(0, k))
        print(output.model_dump_json(indent=2))
        save(output, save_directory, "single.json")

    def search_dataset(self, dataset_path: str, k: int = 5,
                       save_directory: str = "data/output/search_results",
                       index_directory: str = "data/processed") -> None:
        """Retrieve evidence for every question in a JSON dataset."""
        path = Path(dataset_path)
        dataset = RagDataset.model_validate_json(path.read_text("utf-8"))
        retriever = Retriever(index_directory) if k > 0 else None
        results = []
        for q in tqdm(dataset.rag_questions, desc="Searching"):
            hits = retriever.search(q.question, k) if retriever else []
            results.append(MinimalSearchResults(
                question_id=q.question_id, question=q.question,
                retrieved_sources=hits))
        save(StudentSearchResults(search_results=results, k=max(0, k)),
             save_directory, path.name)

    def answer(self, query: str, k: int = 5,
               index_directory: str = "data/processed",
               save_directory: str = "data/output/search_results_and_answer",
               model_name: str = "Qwen/Qwen3-0.6B") -> None:
        """Retrieve evidence and answer one question."""
        q = UnansweredQuestion(question=query)
        hits = Retriever(index_directory).search(query, k) if k > 0 else []
        text = (Generator(model_name).answer(query, hits) if hits
                else "Insufficient retrieved evidence.")
        result = MinimalAnswer(question_id=q.question_id, question=query,
                               retrieved_sources=hits, answer=text)
        output = StudentSearchResultsAndAnswer(search_results=[result],
                                               k=max(0, k))
        print(output.model_dump_json(indent=2))
        save(output, save_directory, "single.json")

    def answer_dataset(self, student_search_results_path: str,
                       save_directory: str = (
                           "data/output/search_results_and_answer"),
                       model_name: str = "Qwen/Qwen3-0.6B") -> None:
        """Generate answers from previously retrieved source locations."""
        path = Path(student_search_results_path)
        data = StudentSearchResults.model_validate_json(
            path.read_text("utf-8"))
        generator = None
        results = []
        for q in tqdm(data.search_results, desc="Generating"):
            text = "Insufficient retrieved evidence."
            if q.retrieved_sources:
                if generator is None:
                    generator = Generator(model_name)
                text = generator.answer(q.question, q.retrieved_sources)
            results.append(MinimalAnswer(**q.model_dump(), answer=text))
        save(StudentSearchResultsAndAnswer(search_results=results, k=data.k),
             save_directory, path.name)

    def evaluate(self, student_search_results_path: str,
                 dataset_path: str) -> None:
        """Report independent recall at standard cutoff values."""
        data = StudentSearchResults.model_validate_json(
            Path(student_search_results_path).read_text("utf-8"))
        dataset = RagDataset.model_validate_json(
            Path(dataset_path).read_text("utf-8"))
        for k in (1, 3, 5, 10):
            if k <= data.k:
                print(f"Recall@{k}: {recall(data, dataset, k):.3f}")
