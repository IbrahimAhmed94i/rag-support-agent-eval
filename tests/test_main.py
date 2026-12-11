from __future__ import annotations

import unittest
from unittest.mock import patch

from pydantic import ValidationError

from src.main import ChatRequest, app, chat


class ChatApiTests(unittest.TestCase):
    def test_chat_route_is_registered_with_request_and_response_models(self) -> None:
        operation = app.openapi()["paths"]["/chat"]["post"]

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
