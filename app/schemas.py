"""Request and response shapes for the API.

Pydantic checks the incoming JSON for us. This keeps validation rules in one
place and gives clear error messages when the input is wrong.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatRequest(BaseModel):
    """What the client sends to POST /chat."""

    # Reject unknown fields so typos don't get silently ignored.
    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1, max_length=4000)
    strategy: Literal["auto", "cheap", "strong"] = "auto"
    use_agent: bool = False

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        """Trim spaces and reject questions that are only whitespace."""
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("question must not be empty or only whitespace")
        return trimmed


class ToolCallInfo(BaseModel):
    """Public info about one tool call (safe fields only)."""

    name: str
    arguments: dict
    status: str


class ChatResponse(BaseModel):
    """What the API returns for a successful /chat request."""

    request_id: str
    answer: str
    model: str
    category: str | None
    reason: str
    latency_ms: float
    estimated_cost: float | None = None
    price_missing: bool = False
    input_tokens: int
    output_tokens: int
    retry_count: int
    fallback_used: bool
    cache_hit: bool = False
    tool_calls: list[ToolCallInfo] = Field(default_factory=list)
