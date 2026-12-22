"""Streamlit AppTest coverage for each dashboard page and password gate."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app.database.connection import create_db_engine
from app.database.repository import Repository

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_FILES = [
    PROJECT_ROOT / "dashboard" / "app.py",
    PROJECT_ROOT / "dashboard" / "pages" / "1_Models.py",
    PROJECT_ROOT / "dashboard" / "pages" / "2_Evaluation.py",
    PROJECT_ROOT / "dashboard" / "pages" / "3_Reliability.py",
]
ALL_DASHBOARD_PAGES = [
    PROJECT_ROOT / "dashboard" / "app.py",
    PROJECT_ROOT / "dashboard" / "pages" / "0_Chat_Playground.py",
    PROJECT_ROOT / "dashboard" / "pages" / "1_Models.py",
    PROJECT_ROOT / "dashboard" / "pages" / "2_Evaluation.py",
    PROJECT_ROOT / "dashboard" / "pages" / "3_Reliability.py",
]


def _repository(database_url: str) -> Repository:
    engine = create_db_engine(database_url)
    repository = Repository(engine)
    repository.create_tables()
    engine.dispose()
    return repository


def _seed_database(database_url: str) -> None:
    engine = create_db_engine(database_url)
    repository = Repository(engine)
    repository.create_tables()
    repository.record_request(
        request={
            "request_id": "dashboard-request",
            "created_at": "2026-12-22T10:00:00.000+00:00",
            "strategy": "auto",
            "question": "PRIVATE_QUESTION_MUST_NOT_LEAK",
            "response": "PRIVATE_RESPONSE_MUST_NOT_LEAK",
            "category": "agent",
            "route_reason": "test fixture",
            "final_model": "model-a",
            "status": 200,
            "latency_ms": 12.0,
            "fallback_used": False,
            "cache_hit": False,
            "eval_run_id": None,
        },
        llm_calls=[
            {
                "request_id": "dashboard-request",
                "created_at": "2026-12-22T10:00:00.000+00:00",
                "purpose": "answer",
                "model": "model-a",
                "attempt": 1,
                "status": "ok",
                "error_type": None,
                "latency_ms": 12.0,
                "input_tokens": 10,
                "output_tokens": 5,
                "estimated_cost": 0.01,
                "price_missing": False,
                "eval_run_id": None,
            }
        ],
        tool_executions=[
            {
                "request_id": "dashboard-request",
                "created_at": "2026-12-22T10:00:00.000+00:00",
                "tool_name": "calculator",
                "arguments": '{"expression":"1+1"}',
                "status": "ok",
                "error_type": None,
                "latency_ms": 1.0,
                "eval_run_id": None,
            }
        ],
    )
    repository.create_run(
        run_id="dashboard-run",
        strategy="auto",
        dataset_name="eval/test.json",
        dataset_sha256="a" * 64,
        planned_cases=1,
        started_at="2026-12-22T09:00:00.000+00:00",
    )
    repository.save_result(
        run_id="dashboard-run",
        test_case_id="T001",
        strategy="auto",
        category="agent",
        expected_category="complex",
        router_category="complex",
        rule_passed=True,
        required_fact_score=1.0,
        final_status="PASS",
        tool_correct=True,
        args_correct=True,
        reason="synthetic result",
        answer_excerpt="synthetic answer excerpt",
    )
    repository.complete_run("dashboard-run", completed_at="2026-12-22T09:01:00.000+00:00")
    engine.dispose()


@pytest.fixture
def app_env(tmp_path, monkeypatch):
    database_path = tmp_path / "dashboard database.sqlite3"
    database_url = f"sqlite:///{database_path}"
    prices_path = tmp_path / "prices.json"
    prices_path.write_text(
        json.dumps({"model-a": {"input_per_1m": 1.0, "output_per_1m": 2.0}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setenv("PRICES_PATH", str(prices_path))
    monkeypatch.delenv("GATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("DASHBOARD_PASSWORD", raising=False)
    st.cache_data.clear()
    return database_path, database_url, prices_path


@pytest.mark.parametrize("page", DASHBOARD_FILES, ids=lambda path: path.stem)
@pytest.mark.parametrize("state", ["seeded", "empty", "missing"])
def test_each_page_smoke_with_seeded_empty_and_missing_databases(
    app_env,
    page: Path,
    state: str,
):
    database_path, database_url, _ = app_env
    if state == "seeded":
        _seed_database(database_url)
    elif state == "empty":
        _repository(database_url)
    else:
        assert not database_path.exists()

    st.cache_data.clear()
    app = AppTest.from_file(str(page), default_timeout=20).run()

    assert not app.exception
    if state == "missing":
        assert any("Database file is missing." in warning.value for warning in app.warning)
    elif state == "empty":
        assert app.info
    else:
        visible = "\n".join(element.value for element in app.get("markdown"))
        assert "PRIVATE_QUESTION_MUST_NOT_LEAK" not in visible
        assert "PRIVATE_RESPONSE_MUST_NOT_LEAK" not in visible


def test_password_gate_wrong_right_and_unset(app_env, monkeypatch):
    _, _, _ = app_env
    _seed_database(app_env[1])
    monkeypatch.setenv("DASHBOARD_PASSWORD", "dashboard-secret")
    st.cache_data.clear()

    wrong = AppTest.from_file(str(DASHBOARD_FILES[0])).run()
    assert len(wrong.text_input) == 1
    wrong.text_input[0].set_value("incorrect")
    wrong.button[0].click()
    wrong.run()
    assert any("Incorrect password." in error.value for error in wrong.error)
    assert not any(element.value == "Overview" for element in wrong.title)

    right = AppTest.from_file(str(DASHBOARD_FILES[0])).run()
    right.text_input[0].set_value("dashboard-secret")
    right.button[0].click()
    right.run()
    assert right.session_state["dashboard_authenticated"] is True
    assert any(element.value == "Overview" for element in right.title)

    monkeypatch.delenv("DASHBOARD_PASSWORD")
    st.cache_data.clear()
    unset = AppTest.from_file(str(DASHBOARD_FILES[0])).run()
    assert not unset.text_input
    assert any(element.value == "Overview" for element in unset.title)


def test_password_gate_supports_utf8_password(app_env, monkeypatch):
    _seed_database(app_env[1])
    monkeypatch.setenv("DASHBOARD_PASSWORD", "méthode-sûre")
    st.cache_data.clear()

    app = AppTest.from_file(str(DASHBOARD_FILES[0])).run()
    app.text_input[0].set_value("méthode-sûre")
    app.button[0].click()
    app.run()

    assert app.session_state["dashboard_authenticated"] is True


@pytest.mark.parametrize("page", DASHBOARD_FILES, ids=lambda path: path.stem)
def test_script_imports_outside_project_python_path(app_env, tmp_path, page: Path):
    _, database_url, prices_path = app_env
    _seed_database(database_url)

    working_directory = tmp_path / "unrelated-working-directory"
    working_directory.mkdir()
    environment = {
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
        "TEMP": str(tmp_path),
        "TMP": str(tmp_path),
        "USERPROFILE": str(tmp_path),
        "HOME": str(tmp_path),
        "PYTHONNOUSERSITE": "1",
        "DATABASE_URL": database_url,
        "PRICES_PATH": str(prices_path),
    }
    launcher = textwrap.dedent(
        """
        import sys
        from pathlib import Path

        script = Path(sys.argv[1]).resolve()
        project_root = next(
            parent.parent
            for parent in script.parents
            if parent.name == "dashboard"
        )
        working_directory = Path.cwd().resolve()
        interpreter_paths = [
            entry
            for entry in sys.path
            if entry and Path(entry).resolve() != working_directory
        ]
        assert str(project_root) not in interpreter_paths
        from streamlit.testing.v1 import AppTest

        sys.path[:] = [str(script.parent), *interpreter_paths]
        app = AppTest.from_file(str(script), default_timeout=30).run()
        if app.exception:
            print(app.exception)
            raise SystemExit(1)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", launcher, str(page)],
        cwd=working_directory,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_dashboard_source_does_not_import_gateway_or_read_request_text():
    all_files = list((PROJECT_ROOT / "dashboard").rglob("*.py"))
    all_source = "\n".join(path.read_text(encoding="utf-8") for path in all_files)
    assert "app.main" not in all_source
    assert "GEMINI_API_KEY" not in all_source

    analytics_files = [
        path
        for path in all_files
        if path.name not in {"chat_client.py", "0_Chat_Playground.py"}
    ]
    analytics_source = "\n".join(path.read_text(encoding="utf-8") for path in analytics_files)
    assert "GATEWAY_API_KEY" not in analytics_source
    assert "question" not in analytics_source
    assert "response" not in analytics_source


@pytest.mark.parametrize("page", ALL_DASHBOARD_PAGES, ids=[page.stem for page in ALL_DASHBOARD_PAGES])
def test_project_root_precedes_dashboard_dir_in_sys_path(tmp_path, page):
    """Simulate `python -m streamlit run dashboard/app.py` where dashboard/ precedes root."""
    db_path = tmp_path / "precedence.db"
    _seed_database(f"sqlite:///{db_path.as_posix()}")

    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in {"PYTHONPATH", "GATEWAY_API_KEY", "GEMINI_API_KEY", "DASHBOARD_PASSWORD"}
    }
    environment["DATABASE_URL"] = f"sqlite:///{db_path.as_posix()}"
    environment["PRICES_PATH"] = str(PROJECT_ROOT / "prices.json")

    launcher = textwrap.dedent(
        f"""
        import sys
        from pathlib import Path
        from streamlit.testing.v1 import AppTest

        project_root = Path({str(PROJECT_ROOT)!r}).resolve()
        dashboard_dir = project_root / "dashboard"
        script = Path({str(page)!r}).resolve()

        # Simulate Streamlit prepending dashboard/ before an existing project_root entry.
        sys.path[:] = [str(dashboard_dir), str(project_root), *sys.path]
        app_test = AppTest.from_file(str(script), default_timeout=30).run()
        if app_test.exception:
            print(app_test.exception)
            raise SystemExit(1)

        import app as root_app
        assert Path(root_app.__file__).resolve() == (project_root / "app" / "__init__.py").resolve()
        assert sys.path[0] == str(project_root)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", launcher],
        cwd=str(PROJECT_ROOT),
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
