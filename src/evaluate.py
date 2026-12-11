"""Evaluate the support agent with a Gemini judge and export CSV results."""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from time import monotonic, sleep
from typing import Any

from src.agent import run_agent
from src.config import CHAT_MODEL, create_chroma_client, create_gemini_client

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "golden_dataset.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "evaluation_results.csv"

CSV_COLUMNS = [
    "ID",
    "Question",
    "Agent Answer",
    "Tool Used (Correct/Incorrect)",
    "Accuracy Score",
    "Relevance Score",
    "Faithfulness Score",
    "Judge Justification",
]
JUDGE_FIELDS = {"accuracy", "relevance", "faithfulness", "justification"}
SCORE_FIELDS = {
    "accuracy": "Accuracy Score",
    "relevance": "Relevance Score",
    "faithfulness": "Faithfulness Score",
}
ALLOWED_TOOLS = {"get_order_status", "search_support_docs", "none"}

JUDGE_SYSTEM_PROMPT = """\
You are a strict evaluator of a customer-support agent. Use only the supplied
question, reference answer, agent answer, tool route, and retrieved sources.
Score:
- accuracy: factual agreement with the reference answer;
- relevance: how directly the answer addresses the question;
- faithfulness: whether the answer is supported by the supplied sources or
  appropriate tool route, with no unsupported claims. Penalize an incorrect
  tool route.
Use integer scores from 1 (poor) to 5 (excellent). Return only a JSON object
with exactly these keys: accuracy, relevance, faithfulness, justification.
The justification must be a concise string. Output ONLY raw JSON: no markdown
fences, prose, or extra fields.
"""
JUDGE_RETRY_PROMPT = (
    "Your previous response was not valid JSON or was missing fields. "
    "Please output ONLY the requested JSON object with no extra text."
)

JUDGE_GENERATION_CONFIG = {
    "response_mime_type": "application/json",
    "temperature": 0,
}
GEMINI_REQUEST_INTERVAL_SECONDS = 4.2


class _RateLimitedGenerativeModel:
    def __init__(self, model: Any, wait_for_quota: Callable[[], None]) -> None:
        self._model = model
        self._wait_for_quota = wait_for_quota

    def generate_content(self, *args: Any, **kwargs: Any) -> Any:
        self._wait_for_quota()
        return self._model.generate_content(*args, **kwargs)


class _RateLimitedGeminiClient:
    def __init__(self, client: Any, interval_seconds: float) -> None:
        self._client = client
        self._interval_seconds = interval_seconds
        self._last_request_at: float | None = None

    def _wait_for_quota(self) -> None:
        now = monotonic()
        if self._last_request_at is not None:
            delay = self._interval_seconds - (now - self._last_request_at)
            if delay > 0:
                sleep(delay)
        self._last_request_at = monotonic()

    def GenerativeModel(self, *args: Any, **kwargs: Any) -> _RateLimitedGenerativeModel:
        model = self._client.GenerativeModel(*args, **kwargs)
        return _RateLimitedGenerativeModel(model, self._wait_for_quota)

    def embed_content(self, *args: Any, **kwargs: Any) -> Any:
        self._wait_for_quota()
        return self._client.embed_content(*args, **kwargs)


def load_dataset(path: Path = DEFAULT_DATASET_PATH) -> list[dict[str, str]]:
    """Load and validate evaluation scenarios from JSON."""
    try:
        dataset = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Dataset is not valid JSON: {path}") from error

    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Dataset must be a non-empty JSON array")

    scenarios: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    required_fields = {"id", "question", "expected_tool", "reference_answer"}
    for index, scenario in enumerate(dataset):
        if not isinstance(scenario, dict) or set(scenario) != required_fields:
            raise ValueError(
                f"Scenario {index + 1} must contain exactly: "
                "id, question, expected_tool, reference_answer"
            )
        if any(
            not isinstance(scenario[field], str) or not scenario[field].strip()
            for field in required_fields
        ):
            raise ValueError(f"Scenario {index + 1} fields must be non-empty strings")
        if scenario["id"] in seen_ids:
            raise ValueError(f"Duplicate scenario ID: {scenario['id']}")
        if scenario["expected_tool"] not in ALLOWED_TOOLS:
            raise ValueError(
                f"Scenario {scenario['id']} has an unsupported expected_tool"
            )
        seen_ids.add(scenario["id"])
        scenarios.append(scenario)
    return scenarios


def _parse_judge_response(raw_response: Any) -> dict[str, int | str]:
    if not isinstance(raw_response, str) or not raw_response.strip():
        raise ValueError("The judge returned an empty response")

    candidate = raw_response.strip()
    fenced_json = re.search(
        r"```(?:json)?\s*(.*?)\s*```",
        candidate,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fenced_json:
        candidate = fenced_json.group(1).strip()

    try:
        result = json.loads(candidate)
    except json.JSONDecodeError as direct_error:
        json_object = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
        if not json_object:
            raise ValueError("The judge returned invalid JSON") from direct_error
        try:
            result = json.loads(json_object.group(0))
        except json.JSONDecodeError as extracted_error:
            raise ValueError("The judge returned invalid JSON") from extracted_error

    if not isinstance(result, dict) or set(result) != JUDGE_FIELDS:
        raise ValueError("The judge response must contain exactly the required fields")
    for field in SCORE_FIELDS:
        score = result[field]
        if type(score) is not int or not 1 <= score <= 5:
            raise ValueError(f"The judge {field} score must be an integer from 1 to 5")
    justification = result["justification"]
    if not isinstance(justification, str) or not justification.strip():
        raise ValueError("The judge must provide a non-empty justification")

    return {
        "accuracy": result["accuracy"],
        "relevance": result["relevance"],
        "faithfulness": result["faithfulness"],
        "justification": justification.strip(),
    }


def _judge_prompt(
    scenario: Mapping[str, str],
    agent_answer: str,
    actual_tool: str,
    sources: list[dict[str, Any]],
) -> str:
    payload = {
        "question": scenario["question"],
        "reference_answer": scenario["reference_answer"],
        "agent_answer": agent_answer,
        "expected_tool": scenario["expected_tool"],
        "actual_tool": actual_tool,
        "retrieved_sources": sources,
    }
    return "Evaluate this scenario:\n" + json.dumps(payload, ensure_ascii=False)


def _route_result(actual_tool: str, expected_tool: str) -> tuple[str, bool]:
    correct = actual_tool == expected_tool
    if correct:
        return f"{actual_tool} (Correct)", True
    return f"{actual_tool} (Incorrect; expected {expected_tool})", False


def _build_summary(rows: list[dict[str, Any]]) -> dict[str, int | float]:
    count = len(rows)
    tool_correct_count = sum(
        row["_tool_correct"] for row in rows
    )
    return {
        "scenario_count": count,
        "average_accuracy": round(
            sum(row["Accuracy Score"] for row in rows) / count, 2
        ),
        "average_relevance": round(
            sum(row["Relevance Score"] for row in rows) / count, 2
        ),
        "average_faithfulness": round(
            sum(row["Faithfulness Score"] for row in rows) / count, 2
        ),
        "tool_correct_count": tool_correct_count,
        "tool_accuracy": round(tool_correct_count / count, 4),
    }


def evaluate_dataset(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    *,
    agent_fn: Callable[[str], Mapping[str, Any]] | None = None,
    judge_model: Any | None = None,
    gemini_client: Any | None = None,
    chroma_client: Any | None = None,
) -> dict[str, Any]:
    """Run every scenario, validate Gemini's scores, and write the CSV."""
    scenarios = load_dataset(dataset_path)

    if agent_fn is None or judge_model is None:
        if gemini_client is None:
            gemini_client = _RateLimitedGeminiClient(
                create_gemini_client(), GEMINI_REQUEST_INTERVAL_SECONDS
            )
    if agent_fn is None:
        if chroma_client is None:
            chroma_client = create_chroma_client()

        def agent_fn(question: str) -> Mapping[str, Any]:
            return run_agent(
                question,
                chroma_client=chroma_client,
                gemini_client=gemini_client,
            )

    if judge_model is None:
        judge_model = gemini_client.GenerativeModel(
            model_name=CHAT_MODEL,
            system_instruction=JUDGE_SYSTEM_PROMPT,
            generation_config=JUDGE_GENERATION_CONFIG,
        )

    rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        agent_result = agent_fn(scenario["question"])
        if not isinstance(agent_result, Mapping):
            raise ValueError(f"Agent result for {scenario['id']} must be an object")

        answer = agent_result.get("answer")
        sources = agent_result.get("sources")
        actual_tool = agent_result.get("tool_used")
        if actual_tool is None:
            actual_tool = "none"
        elif isinstance(actual_tool, str):
            actual_tool = actual_tool.strip()
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Agent answer for {scenario['id']} must be non-empty")
        if not isinstance(sources, list) or not all(
            isinstance(source, dict) for source in sources
        ):
            raise ValueError(
                f"Agent sources for {scenario['id']} must be a list of objects"
            )
        if not isinstance(actual_tool, str) or not actual_tool:
            raise ValueError(f"Agent tool for {scenario['id']} must be a string")

        route_label, tool_correct = _route_result(
            actual_tool, scenario["expected_tool"]
        )
        judge_prompt = _judge_prompt(scenario, answer, actual_tool, sources)
        for attempt in range(3):
            prompt = (
                f"{judge_prompt}\n\n{JUDGE_RETRY_PROMPT}"
                if attempt
                else judge_prompt
            )
            judge_response = judge_model.generate_content(prompt)
            try:
                scores = _parse_judge_response(
                    getattr(judge_response, "text", None)
                )
                break
            except ValueError:
                if attempt == 2:
                    raise
        rows.append(
            {
                "ID": scenario["id"],
                "Question": scenario["question"],
                "Agent Answer": answer,
                "Tool Used (Correct/Incorrect)": route_label,
                "Accuracy Score": scores["accuracy"],
                "Relevance Score": scores["relevance"],
                "Faithfulness Score": scores["faithfulness"],
                "Judge Justification": scores["justification"],
                "_tool_correct": tool_correct,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(
            {column: row[column] for column in CSV_COLUMNS} for row in rows
        )

    return {
        "results": [{column: row[column] for column in CSV_COLUMNS} for row in rows],
        "summary": _build_summary(rows),
    }


def main() -> None:
    """Run the default 20-scenario evaluation and print aggregate metrics."""
    result = evaluate_dataset()
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
