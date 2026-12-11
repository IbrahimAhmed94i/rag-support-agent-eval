from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from src.rag_chain import answer_question


class RagChainTests(unittest.TestCase):
    def setUp(self) -> None:
        self.chunk = {
            "chunk_id": "chunk-1",
            "content": "Refunds are available within 14 days.",
            "metadata": {"heading": "Billing > Refunds"},
        }
        self.gemini_client = Mock()
        self.gemini_client.embed_content.return_value = {
            "embedding": [0.1] * 768
        }
        self.chroma_client = Mock()
        self.chroma_client.get_collection.return_value.query.return_value = {
            "ids": [["chunk-1"]],
            "documents": [[self.chunk["content"]]],
            "metadatas": [[self.chunk["metadata"]]],
        }

    def test_returns_only_model_cited_retrieved_sources(self) -> None:
        model = self.gemini_client.GenerativeModel.return_value
        model.generate_content.return_value = SimpleNamespace(
            text=json.dumps(
                {
                    "answer": "You may request a refund within 14 days.",
                    "sources": ["chunk-1"],
                }
            )
        )

        result = answer_question(
            "Can I get a refund?",
            chroma_client=self.chroma_client,
            gemini_client=self.gemini_client,
        )

        self.assertEqual(
            result["answer"], "You may request a refund within 14 days."
        )
        self.assertEqual(result["sources"][0]["id"], "chunk-1")
        self.assertEqual(result["sources"][0]["content"], self.chunk["content"])
        self.gemini_client.embed_content.assert_called_once_with(
            model="models/gemini-embedding-001",
            content="Can I get a refund?",
            task_type="retrieval_query",
            output_dimensionality=768,
        )
        self.gemini_client.GenerativeModel.assert_called_once()
        self.assertEqual(
            self.gemini_client.GenerativeModel.call_args.kwargs["model_name"],
            "models/gemini-3.5-flash-lite",
        )
        generation_config = self.gemini_client.GenerativeModel.call_args.kwargs[
            "generation_config"
        ]
        self.assertEqual(
            generation_config["response_mime_type"], "application/json"
        )
        self.chroma_client.get_collection.return_value.query.assert_called_once_with(
            query_embeddings=[[0.1] * 768],
            n_results=3,
            include=["documents", "metadatas"],
        )

    def test_returns_insufficient_context_without_calling_chat_model(self) -> None:
        self.chroma_client.get_collection.return_value.query.return_value = {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
        }

        result = answer_question(
            "What is my plan?",
            chroma_client=self.chroma_client,
            gemini_client=self.gemini_client,
        )

        self.assertEqual(result["sources"], [])
        self.assertIn("don't have enough information", result["answer"])
        self.gemini_client.GenerativeModel.assert_not_called()

    def test_rejects_a_source_id_not_in_retrieved_context(self) -> None:
        model = self.gemini_client.GenerativeModel.return_value
        model.generate_content.return_value = SimpleNamespace(
            text='{"answer":"Answer","sources":["unknown"]}'
        )

        with self.assertRaisesRegex(ValueError, "outside retrieved context"):
            answer_question(
                "Can I get a refund?",
                chroma_client=self.chroma_client,
                gemini_client=self.gemini_client,
            )

    def test_rejects_blank_questions(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            answer_question(
                "  ",
                chroma_client=self.chroma_client,
                gemini_client=self.gemini_client,
            )
