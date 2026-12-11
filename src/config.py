"""Environment-backed configuration for the support agent."""

from __future__ import annotations

import os
from dataclasses import dataclass


EMBEDDING_MODEL = "models/text-embedding-004"
CHAT_MODEL = "gemini-1.5-flash"
EMBEDDING_DIMENSIONS = 768
VECTOR_TABLE = "knowledge_chunks"
MATCH_FUNCTION = "match_knowledge_chunks"
RETRIEVAL_COUNT = 3


class ConfigurationError(RuntimeError):
    """Raised when a required application setting is missing."""


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    supabase_url: str
    supabase_key: str


def get_settings() -> Settings:
    """Load required settings, failing explicitly when any are absent."""
    gemini_api_key = os.getenv("GEMINI_API_KEY")
    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_KEY")
    required = {
        "GEMINI_API_KEY": gemini_api_key,
        "SUPABASE_URL": supabase_url,
        "SUPABASE_KEY": supabase_key,
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise ConfigurationError(
            "Missing required environment variables: " + ", ".join(missing)
        )

    return Settings(
        gemini_api_key=gemini_api_key,
        supabase_url=supabase_url,
        supabase_key=supabase_key,
    )


def create_gemini_client():
    """Configure the Gemini SDK from the configured API key."""
    import google.generativeai as genai

    genai.configure(api_key=get_settings().gemini_api_key)
    return genai


def create_supabase_client():
    """Create a Supabase client from the configured project credentials."""
    from supabase import create_client

    settings = get_settings()
    return create_client(settings.supabase_url, settings.supabase_key)
