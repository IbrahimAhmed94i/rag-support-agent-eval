"""Gemini text embedding helper shared by ingestion and retrieval."""

from __future__ import annotations

from typing import Any

from src.config import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL


def embed_text(gemini_client: Any, text: str, *, task_type: str) -> list[float]:
    """Create and validate one Gemini embedding vector."""
    response = gemini_client.embed_content(
        model=EMBEDDING_MODEL,
        content=text,
        task_type=task_type,
        output_dimensionality=EMBEDDING_DIMENSIONS,
    )
    embedding = response["embedding"]
    if len(embedding) != EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSIONS}-dimensional embedding, "
            f"received {len(embedding)} dimensions"
        )
    return embedding
