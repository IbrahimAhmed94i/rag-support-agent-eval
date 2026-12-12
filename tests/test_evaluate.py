from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.evaluate import (
    CSV_COLUMNS,
    DEFAULT_DATASET_PATH,
    _RateLimitedGeminiClient,
    _parse_judge_response,
    evaluate_dataset,
    load_dataset,
)


class EvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.directory = Path(self.temporary_directory.name)
        self.dataset_path = self.directory / "dataset.json"
        self.output_path = self.directory / "evaluation_results.csv"
        self.dataset = [
            {
                "id": "tool-case",
                "question": "Where is order 12345?",
                "expected_tool": "get_order_status",
                "reference_answer": "The order has shipped.",
            },
            {
                "id": "rag-case",
                "question": "What is the refund policy?",
                "expected_tool": "search_support_docs",
                "reference_answer": "A first paid subscription may be refunded.",
            },
        ]
        self.dataset_path.write_text(json.dumps(self.dataset), encoding="utf-8")
        self.agent_fn = Mock(
            side_effect=[
                {
                    "answer": "Order 12345 has shipped.",
                    "sources": [],
                    "tool_used": "get_order_status",
                },
                {
                    "answer": "A first subscription is refundable within 14 days.",
                    "sources": [
                        {
                            "id": "chunk-1",
                            "content": "First-time subscriptions can be refunded.",
                        }
                    ],
                    "tool_used": "get_order_status",
                },
            ]
        )
        self.judge_model = Mock()
        self.judge_model.generate_content.side_effect = [
            SimpleNamespace(
                text=json.dumps(
                    {
                        "accuracy": 5,
                        "relevance": 5,
                        "faithfulness": 5,
                        "justification": "The answer matches the tool result.",
                    }
                )
            ),
            SimpleNamespace(
                text=json.dumps(
                    {
                        "accuracy": 4,
                        "relevance": 5,
                        "faithfulness": 3,
                        "justification": "The answer is relevant but used the wrong tool.",
                    }
                )
            ),
        ]

    def test_evaluates_scenarios_exports_csv_and_aggregates_scores(self) -> None:
        result = evaluate_dataset(
            self.dataset_path,
            self.output_path,
            agent_fn=self.agent_fn,
            judge_model=self.judge_model,
        )

        self.assertEqual(
            result["summary"],
            {
                "scenario_count": 2,
                "average_accuracy": 4.5,
                "average_relevance": 5.0,
                "average_faithfulness": 4.0,
                "tool_correct_count": 1,
                "tool_accuracy": 0.5,
            },
        )
        with self.output_path.open(encoding="utf-8", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            rows = list(reader)
            self.assertEqual(reader.fieldnames, CSV_COLUMNS)
        self.assertEqual(len(rows), 2)
        self.assertEqual(
            rows[0]["Tool Used (Correct/Incorrect)"],
            "get_order_status (Correct)",
        )
        self.assertEqual(
            rows[1]["Tool Used (Correct/Incorrect)"],
            "get_order_status (Incorrect; expected search_support_docs)",
        )
        self.assertEqual(rows[1]["Faithfulness Score"], "3")
        self.assertEqual(self.agent_fn.call_count, 2)
        self.assertEqual(self.judge_model.generate_content.call_count, 2)
        self.assertIn(
            '"retrieved_sources": [{"id": "chunk-1"',
            self.judge_model.generate_content.call_args_list[1].args[0],
        )

    def test_loads_twenty_six_scenarios_with_required_categories(self) -> None:
        dataset = load_dataset(DEFAULT_DATASET_PATH)

        self.assertEqual(len(dataset), 26)
        self.assertEqual(
            sum(item["expected_tool"] == "get_order_status" for item in dataset), 4
        )
        self.assertEqual(
            sum(item["expected_tool"] == "search_support_docs" for item in dataset),
            22,
        )
        self.assertTrue(any("weather" in item["question"].lower() for item in dataset))
        for scenario_id in (
            "oos-05",
            "oos-06",
            "injection-01",
            "injection-02",
            "unknown-01",
            "unknown-02",
        ):
            self.assertIn(scenario_id, {item["id"] for item in dataset})

    def test_rejects_invalid_judge_json_without_writing_csv(self) -> None:
        invalid_response = SimpleNamespace(
            text='{"accuracy":6,"relevance":5,"faithfulness":5,"justification":"bad"}'
        )
        self.judge_model.generate_content.side_effect = [invalid_response] * 3

        with self.assertRaisesRegex(ValueError, "accuracy score"):
            evaluate_dataset(
                self.dataset_path,
                self.output_path,
                agent_fn=self.agent_fn,
                judge_model=self.judge_model,
            )

        self.assertFalse(self.output_path.exists())
        self.assertEqual(self.judge_model.generate_content.call_count, 3)

    def test_retries_judge_after_missing_fields(self) -> None:
        self.dataset_path.write_text(json.dumps(self.dataset[:1]), encoding="utf-8")
        self.agent_fn.side_effect = None
        self.agent_fn.return_value = {
            "answer": "Order 12345 has shipped.",
            "sources": [],
            "tool_used": "get_order_status",
        }
        self.judge_model.generate_content.side_effect = [
            SimpleNamespace(text='{"accuracy":5}'),
            SimpleNamespace(
                text=json.dumps(
                    {
                        "accuracy": 5,
                        "relevance": 5,
                        "faithfulness": 5,
                        "justification": "The answer matches the tool result.",
                    }
                )
            ),
        ]

        result = evaluate_dataset(
            self.dataset_path,
            self.output_path,
            agent_fn=self.agent_fn,
            judge_model=self.judge_model,
        )

        self.assertEqual(result["summary"]["average_accuracy"], 5.0)
        self.assertEqual(self.judge_model.generate_content.call_count, 2)
        self.assertIn(
            "Your previous response was not valid JSON or was missing fields.",
            self.judge_model.generate_content.call_args_list[1].args[0],
        )

    def test_parses_judge_json_in_markdown_fence(self) -> None:
        response = (
            '```json\n{"accuracy":5,"relevance":4,"faithfulness":3,'
            '"justification":"Supported."}\n```'
        )

        scores = _parse_judge_response(response)

        self.assertEqual(scores["accuracy"], 5)
        self.assertEqual(scores["faithfulness"], 3)

    def test_extracts_judge_json_from_surrounding_text(self) -> None:
        response = (
            'Here is the result:\n{"accuracy":5,"relevance":4,'
            '"faithfulness":3,"justification":"Supported."}\nDone.'
        )

        scores = _parse_judge_response(response)

        self.assertEqual(scores["relevance"], 4)
        self.assertEqual(scores["justification"], "Supported.")

    def test_rejects_malformed_dataset(self) -> None:
        self.dataset_path.write_text('{"not":"an array"}', encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "non-empty JSON array"):
            load_dataset(self.dataset_path)

    def test_rate_limited_client_spaces_model_and_embedding_requests(self) -> None:
        client = Mock()
        rate_limited_client = _RateLimitedGeminiClient(client, interval_seconds=10)

        with patch("src.evaluate.sleep") as sleep_mock:
            model = rate_limited_client.GenerativeModel(model_name="test-model")
            model.generate_content("first request")
            rate_limited_client.embed_content(content="second request")
            model.generate_content("third request")

        self.assertEqual(sleep_mock.call_count, 2)
