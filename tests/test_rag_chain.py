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
        self.openai_client = Mock()
        self.openai_client.embeddings.create.return_value = SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.1, 0.2])]
        )
        self.supabase_client = Mock()
        self.supabase_client.rpc.return_value.execute.return_value = SimpleNamespace(
            data=[self.chunk]
        )

    def test_returns_only_model_cited_retrieved_sources(self) -> None:
        self.openai_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            {
                                "answer": "You may request a refund within 14 days.",
                                "sources": ["chunk-1"],
                            }
                        )
                    )
                )
            ]
        )

        result = answer_question(
            "Can I get a refund?",
            supabase_client=self.supabase_client,
            openai_client=self.openai_client,
        )

        self.assertEqual(
            result["answer"], "You may request a refund within 14 days."
        )
        self.assertEqual(result["sources"][0]["id"], "chunk-1")
        self.assertEqual(result["sources"][0]["content"], self.chunk["content"])

    def test_returns_insufficient_context_without_calling_chat_model(self) -> None:
        self.supabase_client.rpc.return_value.execute.return_value = SimpleNamespace(
            data=[]
        )

        result = answer_question(
            "What is my plan?",
            supabase_client=self.supabase_client,
            openai_client=self.openai_client,
        )

        self.assertEqual(result["sources"], [])
        self.assertIn("don't have enough information", result["answer"])
        self.openai_client.chat.completions.create.assert_not_called()

    def test_rejects_a_source_id_not_in_retrieved_context(self) -> None:
        self.openai_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"answer":"Answer","sources":["unknown"]}'
                    )
                )
            ]
        )

        with self.assertRaisesRegex(ValueError, "outside retrieved context"):
            answer_question(
                "Can I get a refund?",
                supabase_client=self.supabase_client,
                openai_client=self.openai_client,
            )

    def test_rejects_blank_questions(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            answer_question(
                "  ",
                supabase_client=self.supabase_client,
                openai_client=self.openai_client,
            )
