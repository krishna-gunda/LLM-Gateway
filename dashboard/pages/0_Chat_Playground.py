"""Interactive Chat Playground connected to the FastAPI POST /chat endpoint."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_project_root = next(
    parent.parent
    for parent in Path(__file__).resolve().parents
    if parent.name == "dashboard"
)
_project_root_str = str(_project_root)
if _project_root_str in sys.path:
    sys.path.remove(_project_root_str)
sys.path.insert(0, _project_root_str)

import streamlit as st

from dashboard import chat_client, ui

st.set_page_config(page_title="Chat Playground — SmartLLM Gateway", layout="wide")

if not ui.require_password():
    st.stop()

if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = []


def _format_value(value: Any) -> str:
    if value is None or value == "":
        return "Not available"
    return str(value)


def _format_cost(data: dict[str, Any]) -> str:
    cost = data.get("estimated_cost")
    if data.get("price_missing") or cost is None:
        return "Not available"
    return f"${float(cost):.6f}"


def _format_latency(data: dict[str, Any]) -> str:
    latency = data.get("latency_ms")
    if latency is None:
        return "Not available"
    return f"{float(latency):.1f} ms"


def _render_metadata(message: dict[str, Any]) -> None:
    data = message.get("metadata") or {}
    strategy = message.get("strategy")
    use_agent = message.get("use_agent")
    tool_calls = data.get("tool_calls")

    with st.expander("Routing & execution details", expanded=False):
        cols = st.columns(4)
        cols[0].metric("Selected model", _format_value(data.get("model")))
        cols[1].metric("Routing category", _format_value(data.get("category")))
        cols[2].metric("Strategy", _format_value(strategy))
        cols[3].metric("Agent mode", "Enabled" if use_agent else "Disabled")

        cols2 = st.columns(3)
        cols2[0].metric("Latency", _format_latency(data))
        cols2[1].metric("Estimated cost", _format_cost(data))
        cols2[2].metric("Request ID", _format_value(data.get("request_id")))

        if isinstance(tool_calls, list) and tool_calls:
            tool_names = ", ".join(str(tc.get("name", "unknown")) for tc in tool_calls)
            st.caption(f"Tools selected: {tool_names}")
            for index, tc in enumerate(tool_calls, start=1):
                args_text = json.dumps(tc.get("arguments", {}), ensure_ascii=False)
                st.text(f"{index}. {tc.get('name', 'unknown')} [{tc.get('status', 'unknown')}] — {args_text}")
        elif use_agent:
            st.caption("Tools selected: None")
        else:
            st.caption("Tools selected: Not available (agent mode disabled)")


with st.sidebar:
    st.subheader("Chat settings")
    strategy = st.selectbox(
        "Routing strategy",
        options=list(chat_client.VALID_STRATEGIES),
        index=0,
        key="chat_strategy",
        help="auto classifies the question; cheap/strong force the simple/complex model.",
    )
    use_agent = st.checkbox(
        "Enable agent tools",
        value=False,
        key="chat_use_agent",
        help="Allows the gateway agent to use calculator, knowledge_lookup, and order_lookup.",
    )
    if st.button("Clear conversation", key="chat_clear"):
        st.session_state["chat_messages"] = []
        st.session_state.pop("chat_error", None)
        st.rerun()

    st.caption(
        "Requests are sent to FastAPI POST /chat and logged to SQLite. "
        "Monitoring pages refresh automatically every 10s or via Refresh."
    )

st.title("Chat Playground")
st.caption("Ask any question through the SmartLLM Gateway backend.")

messages: list[dict[str, Any]] = st.session_state["chat_messages"]
if not messages:
    st.info(
        "Enter any question below to test routing, agent tools, latency, and cost tracking. "
        "Your session history stays in memory only."
    )

for msg in messages:
    if msg["role"] == "error":
        with st.chat_message("assistant"):
            st.error(msg["content"])
    else:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg["role"] == "assistant":
                _render_metadata(msg)

with st.form("chat_playground_form", clear_on_submit=True):
    user_question = st.text_area(
        "Question",
        placeholder="Ask anything (up to 4000 characters)...",
        max_chars=chat_client.MAX_QUESTION_CHARS,
        height=100,
        key="chat_question_input",
    )
    submitted = st.form_submit_button("Send")

if submitted:
    trimmed, validation_error = chat_client.validate_question(user_question)
    if validation_error or trimmed is None:
        st.error(validation_error or "Please enter a question before sending.")
    else:
        st.session_state["chat_messages"].append({"role": "user", "content": trimmed})
        base_url, api_key = chat_client.resolve_gateway_config(secrets=getattr(st, "secrets", None))
        with st.spinner("Sending request to SmartLLM Gateway..."):
            outcome = chat_client.send_chat_request(
                question=trimmed,
                strategy=strategy,
                use_agent=use_agent,
                base_url=base_url,
                api_key=api_key,
            )

        if not outcome.ok or outcome.data is None:
            st.session_state["chat_messages"].append(
                {
                    "role": "error",
                    "content": outcome.error or "Request failed.",
                }
            )
        else:
            st.session_state["chat_messages"].append(
                {
                    "role": "assistant",
                    "content": str(outcome.data.get("answer", "")),
                    "strategy": strategy,
                    "use_agent": use_agent,
                    "metadata": outcome.data,
                }
            )
        st.rerun()
