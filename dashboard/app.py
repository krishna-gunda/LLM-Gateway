"""Overview page for the read-only gateway analytics dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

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

from dashboard import ui

st.set_page_config(page_title="Gateway dashboard", layout="wide")
context = ui.page_context()
if context is None:
    st.stop()

st.title("Overview")
summary = ui.cached_overview(
    context["database_url"],
    context["include_eval"],
    context["start"],
    context["end"],
)
if ui.show_data_error(summary["error"]):
    st.stop()
if summary["total"] == 0:
    st.info("No requests in this date range. Try another range or enable evaluation requests.")

columns = st.columns(4)
columns[0].metric("Total requests", summary["total"])
columns[1].metric("OK requests", summary["ok"])
columns[2].metric("Failed requests", summary["failed"])
columns[3].metric("Cache hits", summary["cache_hits"])

latency_columns = st.columns(4)
latency_columns[0].metric("Average latency", ui.format_number(summary["avg_latency_ms"]) + " ms")
latency_columns[1].metric("P50 latency", ui.format_number(summary["p50_latency_ms"]) + " ms")
latency_columns[2].metric("P95 latency", ui.format_number(summary["p95_latency_ms"]) + " ms")
latency_columns[3].metric("Estimated cost", ui.format_cost(summary["estimated_cost"]))
ui.show_missing_price_warning(summary["calls_with_missing_price"])

st.subheader("Requests per day")
daily = summary["requests_per_day"]
if daily.empty:
    st.info("No daily request data to chart.")
else:
    st.bar_chart(daily.set_index("date"))
