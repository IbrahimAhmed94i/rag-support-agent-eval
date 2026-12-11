"""Streamlit chat interface for the AcmeCloud support agent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from src.agent import run_agent
from src.config import ConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")


def _render_sources(sources: list[dict[str, Any]]) -> None:
    with st.expander("Sources"):
        if not sources:
            st.caption("No sources were retrieved.")
            return

        for source in sources:
            st.markdown(f"**Source: {source.get('id', 'unknown')}**")
            st.write(source.get("content", ""))


def _render_assistant_message(message: dict[str, Any]) -> None:
    st.markdown(message["content"])
    if message.get("tool_used") == "search_support_docs":
        _render_sources(message.get("sources", []))
    elif message.get("tool_used") == "get_order_status":
        st.markdown(
            '<span style="background:#e8f0fe;color:#174ea6;padding:0.25rem '
            '0.6rem;border-radius:999px;font-size:0.85rem">'
            "Tool Used: get_order_status</span>",
            unsafe_allow_html=True,
        )


st.set_page_config(page_title="AcmeCloud Support", page_icon="💬")
st.title("AcmeCloud Support")
st.caption("Ask a question about your account, orders, or AcmeCloud support.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for chat_message in st.session_state.messages:
    with st.chat_message(chat_message["role"]):
        if chat_message["role"] == "assistant":
            _render_assistant_message(chat_message)
        else:
            st.markdown(chat_message["content"])

if question := st.chat_input("How can we help?"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Looking into that..."):
            try:
                result = run_agent(question)
            except (ConfigurationError, ValueError) as error:
                response = f"Unable to answer this question: {error}"
                st.error(response)
                st.session_state.messages.append(
                    {"role": "assistant", "content": response}
                )
            else:
                response = {
                    "role": "assistant",
                    "content": result["answer"],
                    "tool_used": result.get("tool_used"),
                    "sources": result.get("sources", []),
                }
                _render_assistant_message(response)
                st.session_state.messages.append(response)
