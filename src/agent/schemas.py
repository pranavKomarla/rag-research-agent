"""Structured-output models for the agent.

Used to demonstrate that responses can be constrained to a schema rather
than free-form text - handy if this ever needs to feed another service
(e.g. a UI that renders sources separately from the answer body).
"""
from typing import List

from pydantic import BaseModel, Field


class Source(BaseModel):
    document: str = Field(description="Filename the passage came from")
    snippet: str = Field(description="The relevant excerpt used to answer")


class AgentAnswer(BaseModel):
    answer: str = Field(description="The final answer to the user's question")
    sources: List[Source] = Field(
        default_factory=list,
        description="Passages the answer relied on; empty if none were used",
    )
    confidence: float = Field(
        ge=0.0, le=1.0, description="Model's self-rated confidence in the answer"
    )
