from __future__ import annotations

import unittest
from unittest.mock import patch

from pydantic import ValidationError

from src.main import ChatRequest, agent, app, chat


class ChatApiTests(unittest.TestCase):
    def test_chat_route_is_registered_with_request_and_response_models(self) -> None:
        operation = app.openapi()["paths"]["/chat"]["post"]

        self.assertIn("requestBody", operation)
        self.assertIn("200", operation["responses"])

    def test_agent_route_is_registered_with_request_and_response_models(self) -> None:
        operation = app.openapi()["paths"]["/agent"]["post"]

        self.assertIn("requestBody", operation)
        self.assertIn("200", operation["responses"])

    def test_request_rejects_blank_question(self) -> None:
        with self.assertRaises(ValidationError):
            ChatRequest(question="   ")

    @patch("src.main.answer_question")
    def test_chat_returns_answer_and_sources(self, answer_question_mock) -> None:
        answer_question_mock.return_value = {
            "answer": "Reset your password from the sign-in page.",
            "sources": [
                {
                    "id": "chunk-1",
                    "content": "Use Forgot password? on the sign-in page.",
                    "metadata": {"heading": "Account access > Reset your password"},
                }
            ],
        }

        response = chat(ChatRequest(question="How do I reset my password?"))

        self.assertEqual(
            response.answer, "Reset your password from the sign-in page."
        )
        self.assertEqual(response.sources[0].id, "chunk-1")

    @patch("src.main.run_agent")
    def test_agent_returns_answer_sources_and_tool(self, run_agent_mock) -> None:
        run_agent_mock.return_value = {
            "answer": "Order 12345 is Shipped.",
            "sources": [],
            "tool_used": "get_order_status",
        }

        response = agent(ChatRequest(question="Where is order 12345?"))

        run_agent_mock.assert_called_once_with("Where is order 12345?")
        self.assertEqual(response.answer, "Order 12345 is Shipped.")
        self.assertEqual(response.sources, [])
        self.assertEqual(response.tool_used, "get_order_status")
