"""Pydantic models for prompt evaluation requests and responses."""

from pydantic import BaseModel, Field


class PromptCase(BaseModel):
    """Single prompt test case loaded from data/prompts.json."""

    id: str
    prompt: str
    expected_keywords: list[str] = Field(default_factory=list)
