"""Evaluation run details and quality summaries."""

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

ROUTER_NOTE = (
    "Classifier rules were tuned on dev.json, so dev accuracy is not an estimate; "
    "the test.json figure is the held-out result"
)

context = ui.page_context()
if context is None:
    st.stop()

st.title("Evaluation")
initial = ui.cached_evaluations(
    context["database_url"],
    context["prices_path"],
    None,
    context["start"],
    context["end"],
)
if ui.show_data_error(initial["error"]):
    st.stop()

runs = initial["available_runs"]
if not runs:
    st.info("No evaluation runs are recorded in the database.")
    st.stop()

run_ids = [str(run["run_id"]) for run in runs]
selected = st.multiselect(
    "Evaluation runs",
    options=run_ids,
    default=run_ids,
    key="dashboard_eval_runs",
)
result = ui.cached_evaluations(
    context["database_url"],
    context["prices_path"],
    tuple(selected),
    context["start"],
    context["end"],
)
if ui.show_data_error(result["error"]):
    st.stop()
if not result["runs"]:
    st.info("Select one or more evaluation runs to inspect.")
    st.stop()

if result["hash_mismatches"]:
    st.warning(
        "Selected runs have different configuration hashes: "
        + ", ".join(result["hash_mismatches"])
    )

for run in result["runs"]:
    counts = run["counts"]
    status_counts = counts["counts"]
    st.header(f"{run['run_id']} ({run['strategy']})")
    if not run["complete"] or status_counts["ERROR"]:
        st.warning("This run is incomplete or contains ERROR cases.")

    columns = st.columns(5)
    for column, status in zip(columns[:4], ("PASS", "FAIL", "NEEDS_REVIEW", "ERROR")):
        column.metric(status, status_counts[status])
    interval = counts["interval"]
    interval_text = (
        "N/A"
        if interval is None
        else f"{interval[0] * 100:.1f}%–{interval[1] * 100:.1f}%"
    )
    columns[4].metric("Pass rate (Wilson 95%)", f"{ui.format_percent(counts['rate'])} ({interval_text})")

    st.subheader("By category")
    category_rows = []
    for category, value in run["by_category"].items():
        category_rows.append(
            {
                "category": category,
                "total": value["total"],
                **value["counts"],
                "pass_rate": ui.format_percent(value["rate"]),
            }
        )
    if category_rows:
        st.dataframe(pd.DataFrame(category_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No category results are available.")

    st.subheader("Agent accuracy")
    agent = run["agent_accuracy"]
    st.dataframe(
        pd.DataFrame(
            [
                {"metric": "Tool accuracy", "value": ui.format_percent(agent["tool"]), "n": agent["tool_n"]},
                {"metric": "Argument accuracy", "value": ui.format_percent(agent["args"]), "n": agent["args_n"]},
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Router accuracy")
    st.metric("Expected-category match", ui.format_percent(run["router_accuracy"]), help=f"n={run['router_n']}")
    st.caption(ROUTER_NOTE)

    st.subheader("FAIL and NEEDS_REVIEW cases")
    if run["failed_cases"].empty:
        st.info("No FAIL or NEEDS_REVIEW cases.")
    else:
        st.dataframe(run["failed_cases"], use_container_width=True, hide_index=True)

    st.write(
        f"retried or failed attempts: {run['unlinked_requests']} requests, "
        f"cost {run['unlinked_cost']}"
    )
