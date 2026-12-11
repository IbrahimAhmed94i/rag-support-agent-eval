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
        self.supabase_client = Mock()
        self.supabase_client.rpc.return_value.execute.return_value = SimpleNamespace(
            data=[self.chunk]
        )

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
            supabase_client=self.supabase_client,
            gemini_client=self.gemini_client,
        )

        self.assertEqual(
            result["answer"], "You may request a refund within 14 days."
        )
        self.assertEqual(result["sources"][0]["id"], "chunk-1")
        self.assertEqual(result["sources"][0]["content"], self.chunk["content"])
        self.gemini_client.embed_content.assert_called_once_with(
            model="models/text-embedding-004",
            content="Can I get a refund?",
            task_type="retrieval_query",
        )
        self.gemini_client.GenerativeModel.assert_called_once()
        generation_config = self.gemini_client.GenerativeModel.call_args.kwargs[
            "generation_config"
        ]
        self.assertEqual(
            generation_config["response_mime_type"], "application/json"
        )

    def test_returns_insufficient_context_without_calling_chat_model(self) -> None:
        self.supabase_client.rpc.return_value.execute.return_value = SimpleNamespace(
            data=[]
        )

        result = answer_question(
            "What is my plan?",
            supabase_client=self.supabase_client,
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
                supabase_client=self.supabase_client,
                gemini_client=self.gemini_client,
            )

    def test_rejects_blank_questions(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            answer_question(
                "  ",
                supabase_client=self.supabase_client,
                gemini_client=self.gemini_client,
            )
