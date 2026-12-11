from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from src.evaluate import (
    CSV_COLUMNS,
    DEFAULT_DATASET_PATH,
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

    def test_loads_twenty_scenarios_with_required_categories(self) -> None:
        dataset = load_dataset(DEFAULT_DATASET_PATH)

        self.assertEqual(len(dataset), 20)
        self.assertEqual(
            sum(item["expected_tool"] == "get_order_status" for item in dataset), 4
        )
        self.assertEqual(
            sum(item["expected_tool"] == "search_support_docs" for item in dataset),
            16,
        )
        self.assertTrue(any("weather" in item["question"].lower() for item in dataset))

    def test_rejects_invalid_judge_json_without_writing_csv(self) -> None:
        self.judge_model.generate_content.side_effect = None
        self.judge_model.generate_content.return_value = SimpleNamespace(
            text='{"accuracy":6,"relevance":5,"faithfulness":5,"justification":"bad"}'
        )

        with self.assertRaisesRegex(ValueError, "accuracy score"):
            evaluate_dataset(
                self.dataset_path,
                self.output_path,
                agent_fn=self.agent_fn,
                judge_model=self.judge_model,
            )

        self.assertFalse(self.output_path.exists())

    def test_rejects_malformed_dataset(self) -> None:
        self.dataset_path.write_text('{"not":"an array"}', encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "non-empty JSON array"):
            load_dataset(self.dataset_path)
