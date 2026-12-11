from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.ingest import ingest_knowledge_base, split_markdown


class SplitMarkdownTests(unittest.TestCase):
    def test_chunks_preserve_heading_metadata_and_word_limit(self) -> None:
        markdown = (
            "# Billing\n\n"
            "## Refunds\n\n"
            + " ".join(f"policy{i}" for i in range(1100))
        )

        chunks = split_markdown(markdown, max_words=100, overlap_words=10)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk["content"].split()), 100)
            self.assertEqual(chunk["metadata"]["heading"], "Billing > Refunds")
            self.assertTrue(chunk["chunk_id"])

    def test_adjacent_chunks_overlap_within_the_same_section(self) -> None:
        first_paragraph = " ".join(f"first{i}" for i in range(70))
        second_paragraph = " ".join(f"second{i}" for i in range(70))
        chunks = split_markdown(
            f"## Account\n\n{first_paragraph}\n\n{second_paragraph}",
            max_words=81,
            overlap_words=10,
        )

        self.assertEqual(len(chunks), 2)
        first_words = chunks[0]["content"].split()
        second_words = chunks[1]["content"].split()
        self.assertEqual(first_words[-10:], second_words[1:11])
        self.assertEqual(
            chunks[0]["metadata"]["heading"], chunks[1]["metadata"]["heading"]
        )

    def test_headings_inside_fenced_code_are_not_section_boundaries(self) -> None:
        chunks = split_markdown(
            "## Example\n\n```markdown\n## Not a heading\n```\n\nStill here."
        )

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["metadata"]["heading"], "Example")
        self.assertIn("## Not a heading", chunks[0]["content"])

    def test_invalid_chunk_limits_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            split_markdown("Text", max_words=0)
        with self.assertRaises(ValueError):
            split_markdown("Text", overlap_words=-1)

    @patch("src.ingest.create_chroma_client")
    @patch("src.ingest.create_gemini_client")
    def test_ingestion_uses_gemini_document_embeddings(
        self, create_gemini_client: Mock, create_chroma_client: Mock
    ) -> None:
        gemini_client = Mock()
        gemini_client.embed_content.return_value = {"embedding": [0.1] * 768}
        create_gemini_client.return_value = gemini_client
        chroma_client = Mock()
        create_chroma_client.return_value = chroma_client
        knowledge = "# Billing\n\nRefunds are available within 14 days."

        with TemporaryDirectory() as directory:
            path = Path(directory) / "knowledge_base.md"
            path.write_text(knowledge, encoding="utf-8")
            count = ingest_knowledge_base(path)

        self.assertEqual(count, 1)
        gemini_client.embed_content.assert_called_once_with(
            model="models/gemini-embedding-001",
            content="Billing\n\nRefunds are available within 14 days.",
            task_type="retrieval_document",
            output_dimensionality=768,
        )
        chroma_client.get_or_create_collection.assert_called_once_with(
            name="knowledge_chunks",
            metadata={"hnsw:space": "cosine"},
        )
        upserted = chroma_client.get_or_create_collection.return_value.upsert
        self.assertEqual(len(upserted.call_args.kwargs["embeddings"][0]), 768)
        self.assertEqual(
            upserted.call_args.kwargs["documents"],
            ["Billing\n\nRefunds are available within 14 days."],
        )

    @patch("src.ingest.create_chroma_client")
    @patch("src.ingest.create_gemini_client")
    def test_ingestion_rejects_wrong_embedding_dimensions(
        self, create_gemini_client: Mock, create_chroma_client: Mock
    ) -> None:
        gemini_client = Mock()
        gemini_client.embed_content.return_value = {"embedding": [0.1, 0.2]}
        create_gemini_client.return_value = gemini_client
        create_chroma_client.return_value = Mock()

        with TemporaryDirectory() as directory:
            path = Path(directory) / "knowledge_base.md"
            path.write_text("# Billing\n\nRefunds.", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Expected 768-dimensional"):
                ingest_knowledge_base(path)
