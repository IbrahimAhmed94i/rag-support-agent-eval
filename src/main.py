"""FastAPI application exposing the customer-support chat endpoint."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.agent import run_agent
from src.rag_chain import answer_question

app = FastAPI(title="AcmeCloud Support Agent", version="0.1.0")


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=4000)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, question: str) -> str:
        if not question:
            raise ValueError("question must not be blank")
        return question


class Source(BaseModel):
    id: str
    content: str
    metadata: dict[str, Any]


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]


class AgentResponse(ChatResponse):
    tool_used: str


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Answer a customer question using retrieved support documentation."""
    return ChatResponse.model_validate(answer_question(request.question))


@app.post("/agent", response_model=AgentResponse)
def agent(request: ChatRequest) -> AgentResponse:
    """Answer a customer question using an agent tool or support documentation."""
    return AgentResponse.model_validate(run_agent(request.question))
