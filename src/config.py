"""Environment-backed configuration for the support agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "models/gemini-3.5-flash-lite"
EMBEDDING_DIMENSIONS = 768
VECTOR_COLLECTION = "knowledge_chunks"
RETRIEVAL_COUNT = 3


class ConfigurationError(RuntimeError):
    """Raised when a required application setting is missing."""


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str


def get_settings() -> Settings:
    """Load required settings, failing explicitly when any are absent."""
    gemini_api_key = os.getenv("GEMINI_API_KEY")
    if not gemini_api_key:
        raise ConfigurationError(
            "Missing required environment variable: GEMINI_API_KEY"
        )

    return Settings(gemini_api_key=gemini_api_key)


def create_gemini_client():
    """Configure the Gemini SDK from the configured API key."""
    import google.generativeai as genai

    genai.configure(api_key=get_settings().gemini_api_key)
    return genai


def create_chroma_client():
    """Create a persistent Chroma client using the configured data directory."""
    import chromadb

    project_root = Path(__file__).resolve().parents[1]
    persist_directory = Path(
        os.getenv("CHROMA_PERSIST_DIRECTORY", str(project_root / "data" / "chroma"))
    )
    return chromadb.PersistentClient(path=str(persist_directory))
