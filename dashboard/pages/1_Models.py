"""Per-model usage, latency, and cost."""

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

import pandas as pd
import streamlit as st

from dashboard import ui

context = ui.page_context()
if context is None:
    st.stop()

st.title("Models")
result = ui.cached_models(
    context["database_url"],
    context["include_eval"],
    context["start"],
    context["end"],
)
if ui.show_data_error(result["error"]):
    st.stop()

models = result["models"]
if models.empty:
    st.info("No model calls in this date range.")
    st.stop()

ui.show_missing_price_warning(int(models["calls_with_missing_price"].sum()))
display = models.copy()
display["estimated_cost"] = display["estimated_cost"].map(
    lambda value: "N/A" if pd.isna(value) else f"{float(value):.6f}"
)
st.dataframe(display, use_container_width=True, hide_index=True)

st.subheader("Calls by model")
st.bar_chart(models.set_index("model")[["calls", "failed_calls"]])
st.subheader("Tokens by model")
st.bar_chart(models.set_index("model")[["input_tokens", "output_tokens"]])
