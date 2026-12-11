"""Gemini function-calling orchestration for customer-support questions."""

from __future__ import annotations

from typing import Any

from src.config import CHAT_MODEL, create_gemini_client
from src.rag_chain import answer_question

MOCK_ORDERS: dict[str, dict[str, str]] = {
    "12345": {
        "status": "Shipped",
        "delivery_date": "2026-12-15",
    }
}

AGENT_SYSTEM_PROMPT = """\
You are the AcmeCloud customer-support agent. Choose exactly one function for
each user question:
- Use get_order_status for questions about a specific order's status or delivery.
- Use search_support_docs for questions about AcmeCloud products, policies, or
  other support information.
Do not answer from memory; use the selected function's result.
"""


def get_order_status(order_id: str) -> dict[str, str | None]:
    """Look up an order in the mock order database."""
    order = MOCK_ORDERS.get(order_id)
    if order is None:
        return {
            "order_id": order_id,
            "status": "Not found",
            "delivery_date": None,
        }
    return {"order_id": order_id, **order}


def _function_call_from_response(response: Any) -> Any:
    candidates = getattr(response, "candidates", None)
    if not candidates:
        raise ValueError("The agent model did not return a function call")

    parts = getattr(getattr(candidates[0], "content", None), "parts", [])
    calls = [
        function_call
        for part in parts
        if (function_call := getattr(part, "function_call", None))
        and getattr(function_call, "name", None)
    ]
    if len(calls) != 1:
        raise ValueError("The agent model must return exactly one function call")
    return calls[0]


def run_agent(
    question: str,
    *,
    chroma_client: Any | None = None,
    gemini_client: Any | None = None,
) -> dict[str, Any]:
    """Route a question to the order tool or the existing support RAG chain."""
    if not question or not question.strip():
        raise ValueError("question must not be empty")

    if gemini_client is None:
        gemini_client = create_gemini_client()

    def search_support_docs(question: str) -> dict[str, Any]:
        """Answer a support question using retrieved documentation."""
        return answer_question(
            question,
            chroma_client=chroma_client,
            gemini_client=gemini_client,
        )

    model = gemini_client.GenerativeModel(
        model_name=CHAT_MODEL,
        system_instruction=AGENT_SYSTEM_PROMPT,
        tools=[get_order_status, search_support_docs],
    )
    response = model.generate_content(
        question.strip(),
        tool_config={"function_calling_config": {"mode": "ANY"}},
    )
    function_call = _function_call_from_response(response)
    arguments = dict(function_call.args)

    if function_call.name == "get_order_status":
        order = get_order_status(**arguments)
        if order["status"] == "Not found":
            answer = f"I couldn't find order {order['order_id']}."
        else:
            answer = (
                f"Order {order['order_id']} is {order['status']}. "
                f"Expected delivery: {order['delivery_date']}."
            )
        return {
            "answer": answer,
            "sources": [],
            "tool_used": "get_order_status",
        }

    if function_call.name == "search_support_docs":
        result = search_support_docs(**arguments)
        return {
            **result,
            "tool_used": "search_support_docs",
        }

    raise ValueError(
        f"The agent model requested an unknown function: {function_call.name}"
    )
