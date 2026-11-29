"""Data models shared by the RAG pipeline."""

from uuid import uuid4

from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """Describe the location of an excerpt in a source file."""

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """Represent a question before retrieval or generation."""

    question_id: str = Field(default_factory=lambda: str(uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Represent a reference question with its expected answer and sources."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Contain questions loaded from a dataset JSON file."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(UnansweredQuestion):
    """Pair one question with its ranked sources."""

    question_id: str
    retrieved_sources: list[MinimalSource]


class StudentSearchResults(BaseModel):
    """Contain the ranked search results for a batch of questions."""

    search_results: list[MinimalSearchResults]
    k: int = Field(ge=0, strict=True)


class MinimalAnswer(MinimalSearchResults):
    """Attach a written answer to a question and its ranked sources."""

    answer: str


class StudentSearchResultsAndAnswer(BaseModel):
    """Contain generated answers alongside their search results."""

    search_results: list[MinimalAnswer]
    k: int = Field(ge=0, strict=True)
