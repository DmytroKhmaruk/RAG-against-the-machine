"""Validated data exchanged between the RAG stages."""

from uuid import uuid4
from pydantic import BaseModel, Field, model_validator


class MinimalSource(BaseModel):
    """A half-open character range in a source file."""

    file_path: str
    first_character_index: int = Field(ge=0)
    last_character_index: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_range(self) -> "MinimalSource":
        """Reject reversed ranges."""
        if self.last_character_index < self.first_character_index:
            raise ValueError("Invalid source range")
        return self


class UnansweredQuestion(BaseModel):
    """A question without reference evidence."""

    question_id: str = Field(default_factory=lambda: str(uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question with reference evidence and answer."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Input questions."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Ranked evidence for one question."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Generated answer with evidence."""

    answer: str


class StudentSearchResults(BaseModel):
    """Batch retrieval output."""

    search_results: list[MinimalSearchResults]
    k: int = Field(ge=0)


class StudentSearchResultsAndAnswer(BaseModel):
    """Batch generation output."""

    search_results: list[MinimalAnswer]
    k: int = Field(ge=0)


class Chunk(MinimalSource):
    """An indexed source fragment with searchable metadata."""

    text: str
    heading: str = ""
