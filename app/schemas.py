from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


Intent = Literal["doc_query", "small_talk", "capability", "escalation", "adversarial", "unknown"]


class ChatRequest(BaseModel):
    user_id: str = Field(..., description="Unique user/session identifier")
    message: str = Field(..., min_length=1)


class Citation(BaseModel):
    source: str
    section: str
    chunk_id: str
    score: float


class ChatResponse(BaseModel):
    response: str
    intent: Intent
    confidence: float
    retrieval_triggered: bool
    citations: list[Citation] = []
    escalation_required: bool = False

