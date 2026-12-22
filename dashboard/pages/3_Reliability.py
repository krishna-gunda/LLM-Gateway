"""Reliability summary and paginated request history."""

from __future__ import annotations

import math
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

from dashboard import data
from dashboard import ui

PAGE_SIZE = 25

context = ui.page_context()
if context is None:
    st.stop()

st.title("Reliability")
summary = ui.cached_reliability(
    context["database_url"],
    context["include_eval"],
    context["start"],
    context["end"],
)
if ui.show_data_error(summary["error"]):
    st.stop()

if summary["history"].empty:
    st.info("No requests in this date range.")
else:
    metrics = st.columns(3)
    metrics[0].metric("Retries", summary["retries"])
    metrics[1].metric("Fallback requests", summary["fallback_count"])
    metrics[2].metric("Final failures", summary["final_failures"])

    st.subheader("Errors by class")
    if summary["error_types"].empty:
        st.info("No provider errors recorded.")
    else:
        st.dataframe(summary["error_types"], use_container_width=True, hide_index=True)
        st.bar_chart(summary["error_types"].set_index("error_type"))

    st.subheader("Requests by HTTP status")
    st.dataframe(summary["http_statuses"], use_container_width=True, hide_index=True)
    st.bar_chart(summary["http_statuses"].set_index("status"))

st.subheader("Request history")
options = summary["filter_options"]
with st.expander("Filters", expanded=False):
    strategies = st.multiselect("Strategy", options["strategies"], key="reliability_strategies")
    categories = st.multiselect("Category", options["categories"], key="reliability_categories")
    models = st.multiselect("Model", options["models"], key="reliability_models")
    statuses = st.multiselect("HTTP status", options["statuses"], key="reliability_statuses")

filter_args = {
    "strategies": tuple(strategies),
    "categories": tuple(categories),
    "models_filter": tuple(models),
    "statuses": tuple(statuses),
}
first_page = data.paginate_history(
    summary["history"],
    page=0,
    page_size=PAGE_SIZE,
    **filter_args,
)
total_pages = max(1, math.ceil(first_page["total"] / PAGE_SIZE))
page = st.number_input(
    "Page",
    min_value=1,
    max_value=total_pages,
    value=1,
    step=1,
    key="reliability_page",
)
page_result = data.paginate_history(
    summary["history"],
    page=int(page) - 1,
    page_size=PAGE_SIZE,
    **filter_args,
)
if first_page["total"] == 0:
    st.info("No requests match these filters.")
else:
    history = page_result["history"].copy()
    history["estimated_cost"] = history["estimated_cost"].map(
        lambda value: "N/A" if pd.isna(value) else f"{float(value):.6f}"
    )
    st.caption(f"{first_page['total']} matching requests")
    st.dataframe(history, use_container_width=True, hide_index=True)

    request_ids = history["request_id"].astype(str).tolist()
    if request_ids:
        request_id = st.selectbox("Request detail", request_ids)
        detail_result = ui.cached_request_detail(context["database_url"], request_id)
        if ui.show_data_error(detail_result["error"]):
            st.stop()
        detail = detail_result["detail"]
        if detail is not None:
            st.write(
                f"{detail['request_id']} · {detail['created_at']} · "
                f"{detail['strategy']} · {detail['category']} · "
                f"{detail['final_model']} · HTTP {detail['status']}"
            )
            st.markdown("**LLM calls**")
            st.dataframe(pd.DataFrame(detail["llm_calls"]), use_container_width=True, hide_index=True)
            st.markdown("**Tool executions**")
            if detail["tool_executions"]:
                st.dataframe(pd.DataFrame(detail["tool_executions"]), use_container_width=True, hide_index=True)
            else:
                st.info("No tool executions for this request.")
