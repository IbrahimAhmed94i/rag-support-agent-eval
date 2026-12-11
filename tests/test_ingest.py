from __future__ import annotations

import unittest

from src.ingest import split_markdown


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
