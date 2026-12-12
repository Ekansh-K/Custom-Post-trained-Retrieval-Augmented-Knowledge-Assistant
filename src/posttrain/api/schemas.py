from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

QueryText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class RetrieveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: QueryText
    question: QueryText | None = None


class Source(BaseModel):
    source_id: UUID
    title: str
    text: str
    source_url: str


class RankedPassage(Source):
    rank: int = Field(ge=1, le=3)


class RetrieveResponse(BaseModel):
    request_id: UUID
    query: str
    question: str
    search_type: Literal["initial", "followup"]
    index_fingerprint: str
    pipeline_fingerprint: str
    elapsed_ms: float = Field(ge=0)
    passages: list[RankedPassage] = Field(min_length=1, max_length=3)


class SourceResponse(BaseModel):
    index_fingerprint: str
    source: Source


class AnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: QueryText


class EvidencePassage(Source):
    rank: int = Field(ge=1, le=9)


class AnswerResponse(BaseModel):
    request_id: UUID
    question: str
    search_type: Literal["answer"]
    answer: str
    abstained: bool
    stop_reason: str
    search_queries: list[str] = Field(max_length=2)
    policy: Literal["g2_gated_v2"]
    model: dict[str, str]
    index_fingerprint: str
    pipeline_fingerprint: str
    elapsed_ms: float = Field(ge=0)
    passages: list[EvidencePassage] = Field(min_length=1, max_length=9)
