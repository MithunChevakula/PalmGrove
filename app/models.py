"""Pydantic schemas for HTTP requests and responses."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

ToolResultStatus = Literal[
    "success",
    "created",
    "merged",
    "reopened",
    "escalated",
    "saved",
    "refused",
    "error",
]


class ChatRequest(BaseModel):
    """Body payload for POST /chat."""

    message: str = Field(..., min_length=1, max_length=1000)

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("message must not be empty or whitespace")
        if len(value) > 1000:
            raise ValueError("message must not exceed 1000 characters")
        return value


class ToolCallRecord(BaseModel):
    """Structured record of a single tool invocation."""

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    result: ToolResultStatus
    complaint_id: Optional[str] = None
    priority: Optional[str] = None
    assigned_to: Optional[str] = None
    due_by: Optional[str] = None
    reason: Optional[str] = None


class ChatResponse(BaseModel):
    """Response payload for POST /chat."""

    reply: str
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    needs_human: bool = False
    model: str
    response_ms: int


class VoiceResponse(ChatResponse):
    """Response payload for POST /voice."""

    transcript: str


class ActionRecord(BaseModel):
    """Single item returned by GET /actions."""

    tool: str
    complaint_id: Optional[str] = None
    result: str
    reason: Optional[str] = None
    time: str


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: str
    model: str


class ResetResponse(BaseModel):
    """Response payload for POST /reset."""

    status: str
    complaints_loaded: int
    as_of: str
