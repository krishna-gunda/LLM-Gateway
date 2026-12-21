"""SQLAlchemy 2.0 models for the gateway's own SQLite database (Phase 6).

Only safe metadata is stored by default. Question, answer and tool arguments
are stored only when STORE_TEXT=true, and are capped before they reach here.
"""

from __future__ import annotations

from sqlalchemy import Float, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Shared declarative base."""


class RequestRow(Base):
    __tablename__ = "requests"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[str] = mapped_column(String(32), nullable=False)
    strategy: Mapped[str] = mapped_column(String(16), nullable=False)
    question: Mapped[str | None] = mapped_column(Text, nullable=True)
    response: Mapped[str | None] = mapped_column(Text, nullable=True)
    category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    route_reason: Mapped[str | None] = mapped_column(String(255), nullable=True)
    final_model: Mapped[str | None] = mapped_column(String(255), nullable=True)
    status: Mapped[int] = mapped_column(Integer, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    fallback_used: Mapped[bool] = mapped_column(Integer, nullable=False, default=0)
    cache_hit: Mapped[bool] = mapped_column(Integer, nullable=False, default=0)
    eval_run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)

    __table_args__ = (
        Index("ix_requests_created_at", "created_at"),
        Index("ix_requests_request_id", "request_id", unique=True),
        Index("ix_requests_strategy", "strategy"),
        Index("ix_requests_eval_run_id", "eval_run_id"),
    )


class LlmCallRow(Base):
    __tablename__ = "llm_calls"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[str] = mapped_column(String(32), nullable=False)
    purpose: Mapped[str] = mapped_column(String(16), nullable=False)
    model: Mapped[str] = mapped_column(String(255), nullable=False)
    attempt: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    error_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    estimated_cost: Mapped[float | None] = mapped_column(Float, nullable=True)
    price_missing: Mapped[bool] = mapped_column(Integer, nullable=False, default=0)
    eval_run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)

    __table_args__ = (
        Index("ix_llm_calls_created_at", "created_at"),
        Index("ix_llm_calls_request_id", "request_id"),
        Index("ix_llm_calls_model", "model"),
        Index("ix_llm_calls_eval_run_id", "eval_run_id"),
    )


class ToolExecutionRow(Base):
    __tablename__ = "tool_executions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[str] = mapped_column(String(32), nullable=False)
    tool_name: Mapped[str] = mapped_column(String(128), nullable=False)
    arguments: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    error_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    eval_run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)

    __table_args__ = (
        Index("ix_tool_executions_created_at", "created_at"),
        Index("ix_tool_executions_request_id", "request_id"),
        Index("ix_tool_executions_eval_run_id", "eval_run_id"),
    )


class EvalRunRow(Base):
    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    strategy: Mapped[str] = mapped_column(String(16), nullable=False)
    dataset_name: Mapped[str] = mapped_column(String(128), nullable=False)
    dataset_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    planned_cases: Mapped[int] = mapped_column(Integer, nullable=False)
    started_at: Mapped[str] = mapped_column(String(32), nullable=False)
    completed_at: Mapped[str | None] = mapped_column(String(32), nullable=True)

    __table_args__ = (
        Index("ix_eval_runs_run_id", "run_id", unique=True),
        Index("ix_eval_runs_strategy", "strategy"),
    )


class EvalResultRow(Base):
    __tablename__ = "eval_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    test_case_id: Mapped[str] = mapped_column(String(64), nullable=False)
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    strategy: Mapped[str] = mapped_column(String(16), nullable=False)
    category: Mapped[str] = mapped_column(String(16), nullable=False)
    expected_category: Mapped[str] = mapped_column(String(16), nullable=False)
    router_category: Mapped[str | None] = mapped_column(String(16), nullable=True)
    rule_passed: Mapped[bool] = mapped_column(Integer, nullable=False)
    required_fact_score: Mapped[float] = mapped_column(Float, nullable=False)
    tool_correct: Mapped[bool | None] = mapped_column(Integer, nullable=True)
    args_correct: Mapped[bool | None] = mapped_column(Integer, nullable=True)
    judge_verdict: Mapped[str | None] = mapped_column(String(16), nullable=True)
    judge_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    final_status: Mapped[str] = mapped_column(String(16), nullable=False)
    reason: Mapped[str | None] = mapped_column(String(500), nullable=True)
    # Synthetic dataset answer excerpt only; never used for real user text.
    answer_excerpt: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    human_status: Mapped[str | None] = mapped_column(String(16), nullable=True)
    human_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[str] = mapped_column(String(32), nullable=False)

    __table_args__ = (
        UniqueConstraint("run_id", "test_case_id", name="uq_eval_results_run_case"),
        Index("ix_eval_results_run_id", "run_id"),
        Index("ix_eval_results_final_status", "final_status"),
    )
