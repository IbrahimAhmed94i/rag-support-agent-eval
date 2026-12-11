"""Markdown chunking and Supabase pgvector ingestion."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from src.config import (
    EMBEDDING_MODEL,
    VECTOR_TABLE,
    create_openai_client,
    create_supabase_client,
)

MAX_CHUNK_WORDS = 900
CHUNK_OVERLAP_WORDS = 120
EMBEDDING_BATCH_SIZE = 64
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def _word_count(text: str) -> int:
    return len(text.split())


def _split_long_paragraph(paragraph: str, max_words: int) -> list[str]:
    """Keep sentences intact where possible, splitting oversized sentences."""
    if _word_count(paragraph) <= max_words:
        return [paragraph]

    sentences = _SENTENCE.split(paragraph)
    parts: list[str] = []
    current: list[str] = []
    current_count = 0

    for sentence in sentences:
        words = sentence.split()
        if len(words) > max_words:
            if current:
                parts.append(" ".join(current))
                current = []
                current_count = 0
            for start in range(0, len(words), max_words):
                parts.append(" ".join(words[start : start + max_words]))
            continue

        if current and current_count + len(words) > max_words:
            parts.append(" ".join(current))
            current = []
            current_count = 0
        current.append(sentence)
        current_count += len(words)

    if current:
        parts.append(" ".join(current))
    return parts


def _markdown_sections(markdown: str) -> list[tuple[list[str], list[str]]]:
    """Return heading paths and paragraph text, ignoring headings in code fences."""
    sections: list[tuple[list[str], list[str]]] = []
    heading_stack: list[str] = []
    paragraphs: list[str] = []
    paragraph_lines: list[str] = []
    fence_marker: str | None = None

    def flush_paragraph() -> None:
        if paragraph_lines:
            paragraphs.append("\n".join(paragraph_lines).strip())
            paragraph_lines.clear()

    def flush_section() -> None:
        flush_paragraph()
        if paragraphs:
            sections.append((heading_stack.copy() or ["General"], paragraphs.copy()))
            paragraphs.clear()

    for line in markdown.splitlines():
        stripped = line.strip()
        fence = re.match(r"^(```+|~~~+)", stripped)
        if fence:
            marker = fence.group(1)[0]
            if fence_marker is None:
                fence_marker = marker
            elif fence_marker == marker:
                fence_marker = None
            paragraph_lines.append(line)
            continue

        heading = _HEADING.match(stripped) if fence_marker is None else None
        if heading:
            flush_section()
            level = len(heading.group(1))
            heading_stack = heading_stack[: level - 1]
            heading_stack.append(heading.group(2).strip())
        elif not stripped:
            flush_paragraph()
        else:
            paragraph_lines.append(line)

    flush_section()
    return sections


def split_markdown(
    markdown: str,
    *,
    source: str = "knowledge_base.md",
    max_words: int = MAX_CHUNK_WORDS,
    overlap_words: int = CHUNK_OVERLAP_WORDS,
) -> list[dict[str, Any]]:
    """Split markdown at section and paragraph boundaries with bounded overlap."""
    if max_words < 1:
        raise ValueError("max_words must be at least 1")
    if overlap_words < 0:
        raise ValueError("overlap_words cannot be negative")

    chunks: list[dict[str, Any]] = []
    for heading_path, paragraphs in _markdown_sections(markdown):
        heading = " > ".join(heading_path)
        heading_words = _word_count(heading)
        body_limit = max_words - heading_words
        if body_limit < 1:
            raise ValueError(f"Heading exceeds the {max_words}-word chunk limit")

        atoms = [
            part
            for paragraph in paragraphs
            for part in _split_long_paragraph(paragraph, body_limit)
            if part
        ]
        current_parts: list[str] = []
        current_count = 0

        def emit() -> str:
            body = "\n\n".join(part for part in current_parts if part)
            content = f"{heading}\n\n{body}" if body else heading
            digest = hashlib.sha256(f"{source}\n{content}".encode("utf-8")).hexdigest()
            chunks.append(
                {
                    "chunk_id": digest,
                    "content": content,
                    "metadata": {"source": source, "heading": heading},
                }
            )
            return body

        for atom in atoms:
            atom_count = _word_count(atom)
            if current_parts and current_count + atom_count > body_limit:
                previous_body = emit()
                overlap = previous_body.split()[-overlap_words:] if overlap_words else []
                allowed_overlap = max(0, body_limit - atom_count)
                prefix_words = overlap[-allowed_overlap:] if allowed_overlap else []
                prefix = " ".join(prefix_words)
                prefix_count = len(prefix_words)
                current_parts = [prefix, atom]
                current_count = prefix_count + atom_count
            else:
                current_parts.append(atom)
                current_count += atom_count

        if current_parts:
            emit()

    return chunks


def ingest_knowledge_base(path: Path | None = None) -> int:
    """Embed and upsert the knowledge base; return the number of chunks stored."""
    project_root = Path(__file__).resolve().parents[1]
    knowledge_path = path or project_root / "data" / "knowledge_base.md"
    markdown = knowledge_path.read_text(encoding="utf-8")
    chunks = split_markdown(markdown, source=knowledge_path.name)
    if not chunks:
        raise ValueError(f"No content chunks found in {knowledge_path}")

    openai_client = create_openai_client()
    supabase_client = create_supabase_client()

    for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        batch = chunks[start : start + EMBEDDING_BATCH_SIZE]
        embedding_response = openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=[chunk["content"] for chunk in batch],
        )
        records = [
            {
                **chunk,
                "embedding": embedding.embedding,
            }
            for chunk, embedding in zip(batch, embedding_response.data, strict=True)
        ]
        (
            supabase_client.table(VECTOR_TABLE)
            .upsert(records, on_conflict="chunk_id")
            .execute()
        )

    return len(chunks)


if __name__ == "__main__":
    print(f"Ingested {ingest_knowledge_base()} knowledge-base chunks.")
