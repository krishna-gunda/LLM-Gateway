"""Shared Streamlit authentication, filters, and short-lived data caches."""

from __future__ import annotations

import hmac
import os
from datetime import date
from typing import Any, Sequence

import streamlit as st

from dashboard import data

CACHE_TTL_SECONDS = 10


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def cached_overview(database_url: str, include_eval: bool, start: date | None, end: date | None):
    return data.overview(
        database_url,
        include_eval=include_eval,
        start_date=start,
        end_date=end,
    )


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def cached_models(database_url: str, include_eval: bool, start: date | None, end: date | None):
    return data.models(
        database_url,
        include_eval=include_eval,
        start_date=start,
        end_date=end,
    )


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def cached_reliability(database_url: str, include_eval: bool, start: date | None, end: date | None):
    return data.reliability(
        database_url,
        include_eval=include_eval,
        start_date=start,
        end_date=end,
    )


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def cached_evaluations(
    database_url: str,
    prices_path: str,
    run_ids: tuple[str, ...] | None,
    start: date | None,
    end: date | None,
):
    return data.evaluations(
        database_url,
        prices_path,
        selected_run_ids=run_ids,
        start_date=start,
        end_date=end,
    )


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def cached_request_detail(database_url: str, request_id: str):
    return data.request_detail(database_url, request_id)


def require_password() -> bool:
    password = os.getenv("DASHBOARD_PASSWORD", "")
    if not password or st.session_state.get("dashboard_authenticated"):
        return True

    with st.form("dashboard_password_form"):
        supplied = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Unlock")
    if submitted:
        if hmac.compare_digest(supplied.encode("utf-8"), password.encode("utf-8")):
            st.session_state["dashboard_authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    return False


def page_context() -> dict[str, Any] | None:
    if not require_password():
        return None

    database_url, prices_path = data.runtime_config()
    with st.sidebar:
        include_eval = st.checkbox(
            "Include evaluation requests",
            value=False,
            key="dashboard_include_eval",
        )
        selected_dates = st.date_input(
            "Date range",
            value=(date(1970, 1, 1), date.today()),
            key="dashboard_date_range",
        )
        if st.button("Refresh", key="dashboard_refresh"):
            st.cache_data.clear()
            st.rerun()

    start: date | None = None
    end: date | None = None
    if isinstance(selected_dates, (tuple, list)):
        if len(selected_dates) == 2:
            start, end = selected_dates
        elif len(selected_dates) == 1:
            start = end = selected_dates[0]
    elif isinstance(selected_dates, date):
        start = end = selected_dates

    if start == date(1970, 1, 1) and end == date.today():
        start = end = None

    st.caption(data.price_caption(prices_path))
    return {
        "database_url": database_url,
        "prices_path": prices_path,
        "include_eval": include_eval,
        "start": start,
        "end": end,
    }


def show_data_error(error: str | None) -> bool:
    if not error:
        return False
    st.warning(error)
    st.info("Dashboard data is unavailable. Check that the database exists and is not locked.")
    return True


def format_percent(value: float | None) -> str:
    return "N/A" if value is None else f"{value * 100:.1f}%"


def format_number(value: float | int | None, *, decimals: int = 1) -> str:
    return "N/A" if value is None else f"{float(value):,.{decimals}f}"


def format_cost(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.6f}"


def show_missing_price_warning(count: int) -> None:
    if count:
        st.warning(f"{count} successful call(s) lack a configured price; total cost is N/A.")


def tuple_options(values: Sequence[Any]) -> tuple[Any, ...]:
    return tuple(values)
