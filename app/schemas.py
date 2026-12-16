"""Pydantic request and response models for prompt evaluation."""

from typing import Literal
from pydantic import BaseModel, Field

ProviderName = Literal["groq", "gemini"]


class EvaluationRequest(BaseModel):
    """Input payload for evaluating a prompt and its generated response."""

    prompt: str = Field(..., min_length=1, description="Original prompt sent to a model.")
    response: str = Field(..., min_length=1, description="Model output to evaluate.")
    criteria: list[str] = Field(
        default_factory=lambda: ["clarity", "relevance", "completeness"],
        min_length=1,
        description="Rubric criteria to score from 1 to 10.",
    )
    provider: ProviderName | None = Field(
        default=None,
        description="Optional provider override ('groq' or 'gemini').",
    )


class CriterionScore(BaseModel):
    """Score and brief justification for a single rubric criterion."""

    criterion: str
    score: float = Field(..., ge=0.0, le=10.0)
    reason: str


class EvaluationResponse(BaseModel):
    """Structured evaluation result returned by the API."""

    provider: ProviderName
    model: str
    overall_score: float = Field(..., ge=0.0, le=10.0)
    criteria_scores: list[CriterionScore]
    summary: str
