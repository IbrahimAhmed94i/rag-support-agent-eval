from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.agent import get_order_status, run_agent


def function_call_response(name: str, **arguments: str) -> SimpleNamespace:
    return SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    parts=[
                        SimpleNamespace(
                            function_call=SimpleNamespace(
                                name=name,
                                args=arguments,
                            )
                        )
                    ]
                )
            )
        ]
    )


class AgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.gemini_client = Mock()
        self.chroma_client = Mock()
        self.model = self.gemini_client.GenerativeModel.return_value

    def test_order_tool_returns_mock_order_and_handles_unknown_ids(self) -> None:
        self.assertEqual(
            get_order_status("12345"),
            {
                "order_id": "12345",
                "status": "Shipped",
                "delivery_date": "2026-12-15",
            },
        )
        self.assertEqual(
            get_order_status("unknown"),
            {
                "order_id": "unknown",
                "status": "Not found",
                "delivery_date": None,
            },
        )

    @patch("src.agent.answer_question")
    def test_routes_order_function_call_to_order_tool(
        self, answer_question_mock: Mock
    ) -> None:
        self.model.generate_content.return_value = function_call_response(
            "get_order_status", order_id="12345"
        )

        result = run_agent(
            "Where is order 12345?",
            chroma_client=self.chroma_client,
            gemini_client=self.gemini_client,
        )

        self.assertEqual(
            result,
            {
                "answer": (
                    "Order 12345 is Shipped. Expected delivery: 2026-12-15."
                ),
                "sources": [],
                "tool_used": "get_order_status",
            },
        )
        answer_question_mock.assert_not_called()
        self.gemini_client.GenerativeModel.assert_called_once()
        self.assertEqual(
            self.gemini_client.GenerativeModel.call_args.kwargs["tools"][0].__name__,
            "get_order_status",
        )

    @patch("src.agent.answer_question")
    def test_routes_support_function_call_to_rag_chain(
        self, answer_question_mock: Mock
    ) -> None:
        answer_question_mock.return_value = {
            "answer": "Refunds are available within 14 days.",
            "sources": [
                {"id": "chunk-1", "content": "Refund policy", "metadata": {}}
            ],
        }
        self.model.generate_content.return_value = function_call_response(
            "search_support_docs", question="What is the refund policy?"
        )

        result = run_agent(
            "What is the refund policy?",
            chroma_client=self.chroma_client,
            gemini_client=self.gemini_client,
        )

        answer_question_mock.assert_called_once_with(
            "What is the refund policy?",
            chroma_client=self.chroma_client,
            gemini_client=self.gemini_client,
        )
        self.assertEqual(result["answer"], "Refunds are available within 14 days.")
        self.assertEqual(result["sources"][0]["id"], "chunk-1")
        self.assertEqual(result["tool_used"], "search_support_docs")
        self.assertEqual(
            self.model.generate_content.call_args.kwargs["tool_config"],
            {"function_calling_config": {"mode": "ANY"}},
        )

    def test_rejects_blank_questions(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            run_agent("  ", gemini_client=self.gemini_client)
