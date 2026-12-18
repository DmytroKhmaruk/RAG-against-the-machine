*This project has been created as part of the 42 curriculum by dkhmaruk.*

## Description
A local retrieval-augmented generation pipeline for the supplied vLLM codebase.

## Instructions
Install uv, place the supplied corpus and datasets under data/, and run `uv sync`.
The model is downloaded on first generation; allow sufficient disk space.

## System architecture
Chunker → BM25 index → retriever → token-budgeted prompt → Qwen → Pydantic JSON.

## Chunking strategy
Python AST class/function boundaries; Markdown headings and paragraph/newline
boundaries. Oversized sections use overlapping windows. Offsets are half-open
character ranges into the original decoded text. Maximum size is 2000.

## Retrieval method
An inverted index stores term counts. BM25 uses k1=1.5 and b=0.75.
Tokenization preserves complete identifiers and splits CamelCase and snake_case.
File paths and headings contribute to matching. Strongly overlapping hits are
suppressed. The index is persisted with pickle; only load trusted local indexes.

## Example usage
```sh
uv run python -m src index --max_chunk_size 2000
uv run python -m src search 'How does the KV cache work?' --k 5
uv run python -m src search_dataset --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json --k 10 --save_directory data/output/search_results/UnansweredQuestions
uv run python -m src evaluate --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
uv run python -m src answer 'How does the KV cache work?' --k 5
uv run python -m src answer_dataset --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

## Performance analysis
Not yet benchmarked on the official corpus. Required: docs recall@5 >= 0.8,
code recall@5 >= 0.5, indexing <= 300 s, retrieval of 200 questions <= 90 s.
Record measured results here and compare alternative chunk sizes.

## Design decisions
Lexical retrieval has no model dependency. Qwen is loaded only for generation.
A token budget controls evidence selection; Python produces validated JSON.

## Challenges faced
Identifier matching, source offsets, overlapping fragments, and context limits
are addressed by identifier splitting, exact slicing, deduplication and token
counting. Official corpus testing is still required.

## Resources
- https://docs.python.org/3/library/ast.html
- https://docs.pydantic.dev/
- https://huggingface.co/Qwen/Qwen3-0.6B
- https://nlp.stanford.edu/IR-book/
