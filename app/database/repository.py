"""All gateway persistence and analytics queries (Phase 6).

This is the only module that talks to the gateway database. Business logic
passes plain dictionaries in and receives plain dicts/lists back.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import Integer, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.database.models import (
    Base,
    EvalResultRow,
    EvalRunRow,
    LlmCallRow,
    RequestRow,
    ToolExecutionRow,
)

RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")
VALID_EVAL_STATUSES = frozenset({"PASS", "FAIL", "NEEDS_REVIEW", "ERROR"})


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _cap(value: str | None, limit: int) -> str | None:
    return value[:limit] if value is not None else None


def nearest_rank(values: list[float], percentile: float) -> float | None:
    """Nearest-rank percentile (p50/p95): sort, then take ceil(p*n)-1."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return float(ordered[rank - 1])


class Repository:
    """Gateway database access layer."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def create_tables(self) -> None:
        Base.metadata.create_all(self.engine)

    # ---------------- writes ----------------

    def record_request(
        self,
        *,
        request: dict[str, Any],
        llm_calls: list[dict[str, Any]],
        tool_executions: list[dict[str, Any]],
    ) -> None:
        """Store one request with its LLM calls and tool executions atomically."""
        with Session(self.engine) as session:
            with session.begin():
                session.add(RequestRow(**request))
                for call in llm_calls:
                    session.add(LlmCallRow(**call))
                for tool in tool_executions:
                    session.add(ToolExecutionRow(**tool))

    # ---------------- helpers ----------------

    @staticmethod
    def _filter_requests(
        statement,
        model,
        *,
        eval_run_id: str | None,
        include_eval: bool,
    ):
        if eval_run_id:
            # An explicit eval filter means "show that run", even with the
            # default include_eval=False. Otherwise exclude all eval rows.
            statement = statement.where(model.eval_run_id == eval_run_id)
        elif not include_eval:
            statement = statement.where(model.eval_run_id.is_(None))
        return statement

    def _filtered_request_ids(
        self,
        *,
        eval_run_id: str | None,
        include_eval: bool,
    ):
        statement = self._filter_requests(
            select(RequestRow.request_id),
            RequestRow,
            eval_run_id=eval_run_id,
            include_eval=include_eval,
        )
        return statement

    @staticmethod
    def _request_dict(row: RequestRow) -> dict[str, Any]:
        return {
            "request_id": row.request_id,
            "created_at": row.created_at,
            "strategy": row.strategy,
            "question": row.question,
            "response": row.response,
            "category": row.category,
            "route_reason": row.route_reason,
            "final_model": row.final_model,
            "status": row.status,
            "latency_ms": row.latency_ms,
            "fallback_used": bool(row.fallback_used),
            "cache_hit": bool(row.cache_hit),
            "eval_run_id": row.eval_run_id,
        }

    @staticmethod
    def _call_dict(row: LlmCallRow) -> dict[str, Any]:
        return {
            "id": row.id,
            "request_id": row.request_id,
            "created_at": row.created_at,
            "purpose": row.purpose,
            "model": row.model,
            "attempt": row.attempt,
            "status": row.status,
            "error_type": row.error_type,
            "latency_ms": row.latency_ms,
            "input_tokens": row.input_tokens,
            "output_tokens": row.output_tokens,
            "estimated_cost": row.estimated_cost,
            "price_missing": bool(row.price_missing),
            "eval_run_id": row.eval_run_id,
        }

    @staticmethod
    def _tool_dict(row: ToolExecutionRow) -> dict[str, Any]:
        return {
            "id": row.id,
            "request_id": row.request_id,
            "created_at": row.created_at,
            "tool_name": row.tool_name,
            "arguments": row.arguments,
            "status": row.status,
            "error_type": row.error_type,
            "latency_ms": row.latency_ms,
            "eval_run_id": row.eval_run_id,
        }

    # ---------------- reads ----------------

    def get_request(self, request_id: str) -> dict[str, Any] | None:
        with Session(self.engine) as session:
            row = session.scalar(select(RequestRow).where(RequestRow.request_id == request_id))
            if row is None:
                return None
            detail = self._request_dict(row)
            detail["llm_calls"] = [
                self._call_dict(call)
                for call in session.scalars(
                    select(LlmCallRow)
                    .where(LlmCallRow.request_id == request_id)
                    .order_by(LlmCallRow.id)
                )
            ]
            detail["tool_executions"] = [
                self._tool_dict(tool)
                for tool in session.scalars(
                    select(ToolExecutionRow)
                    .where(ToolExecutionRow.request_id == request_id)
                    .order_by(ToolExecutionRow.id)
                )
            ]
            return detail

    def history(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        eval_run_id: str | None = None,
        include_eval: bool = False,
    ) -> list[dict[str, Any]]:
        statement = self._filter_requests(
            select(RequestRow),
            RequestRow,
            eval_run_id=eval_run_id,
            include_eval=include_eval,
        )
        statement = statement.order_by(RequestRow.created_at.desc(), RequestRow.id.desc()).limit(limit).offset(offset)
        with Session(self.engine) as session:
            return [self._request_dict(row) for row in session.scalars(statement)]

    def overview(
        self,
        *,
        eval_run_id: str | None = None,
        include_eval: bool = False,
    ) -> dict[str, Any]:
        with Session(self.engine) as session:
            request_stmt = self._filter_requests(
                select(RequestRow),
                RequestRow,
                eval_run_id=eval_run_id,
                include_eval=include_eval,
            )
            rows = list(session.scalars(request_stmt))
            statuses: dict[str, int] = {}
            latencies: list[float] = []
            cache_hits = 0
            for row in rows:
                statuses[str(row.status)] = statuses.get(str(row.status), 0) + 1
                if row.cache_hit:
                    cache_hits += 1
                else:
                    latencies.append(float(row.latency_ms))

            ids_stmt = self._filtered_request_ids(
                eval_run_id=eval_run_id,
                include_eval=include_eval,
            )
            call_rows = list(
                session.scalars(
                    select(LlmCallRow).where(LlmCallRow.request_id.in_(ids_stmt))
                )
            )

        successful_calls = [call for call in call_rows if call.status == "ok"]
        missing_price = sum(1 for call in successful_calls if bool(call.price_missing))
        known_costs = [float(call.estimated_cost) for call in call_rows if call.estimated_cost is not None]
        input_tokens = sum(call.input_tokens or 0 for call in call_rows)
        output_tokens = sum(call.output_tokens or 0 for call in call_rows)

        return {
            "requests": len(rows),
            "status_counts": statuses,
            "cache_hits": cache_hits,
            "llm_calls": len(call_rows),
            "failed_llm_calls": sum(1 for call in call_rows if call.status != "ok"),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "avg_latency_ms": (sum(latencies) / len(latencies)) if latencies else None,
            "p50_latency_ms": nearest_rank(latencies, 0.50),
            "p95_latency_ms": nearest_rank(latencies, 0.95),
            "latency_basis": "non-cache requests; nearest-rank percentile",
            "estimated_cost_known_prices_only": sum(known_costs) if known_costs else 0.0,
            "calls_with_missing_price": missing_price,
            "total_cost_is_complete": missing_price == 0,
        }

    def by_model(
        self,
        *,
        eval_run_id: str | None = None,
        include_eval: bool = False,
    ) -> list[dict[str, Any]]:
        ids_stmt = self._filtered_request_ids(
            eval_run_id=eval_run_id,
            include_eval=include_eval,
        )
        statement = (
            select(
                LlmCallRow.model.label("model"),
                func.count(LlmCallRow.id).label("calls"),
                func.sum(func.cast(LlmCallRow.status == "ok", Integer)).label("successful_calls"),
                func.sum(func.cast(LlmCallRow.status != "ok", Integer)).label("failed_calls"),
                func.coalesce(func.sum(LlmCallRow.input_tokens), 0).label("input_tokens"),
                func.coalesce(func.sum(LlmCallRow.output_tokens), 0).label("output_tokens"),
                func.coalesce(func.sum(LlmCallRow.estimated_cost), 0.0).label("cost"),
                func.sum(func.cast(LlmCallRow.price_missing.is_(True), Integer)).label("missing_price"),
                func.avg(LlmCallRow.latency_ms).label("avg_latency_ms"),
            )
            .where(LlmCallRow.request_id.in_(ids_stmt))
            .group_by(LlmCallRow.model)
            .order_by(LlmCallRow.model)
        )
        with Session(self.engine) as session:
            rows = session.execute(statement).mappings().all()

        result: list[dict[str, Any]] = []
        for row in rows:
            data = dict(row)
            missing_price = int(data.pop("missing_price") or 0)
            result.append(
                {
                    "model": data["model"],
                    "calls": int(data["calls"]),
                    "successful_calls": int(data["successful_calls"] or 0),
                    "failed_calls": int(data["failed_calls"] or 0),
                    "input_tokens": int(data["input_tokens"] or 0),
                    "output_tokens": int(data["output_tokens"] or 0),
                    "estimated_cost_known_prices_only": float(data["cost"] or 0.0),
                    "calls_with_missing_price": missing_price,
                    "total_cost_is_complete": missing_price == 0,
                    "avg_latency_ms": float(data["avg_latency_ms"]) if data["avg_latency_ms"] is not None else None,
                }
            )
        return result

    def by_strategy(
        self,
        *,
        eval_run_id: str | None = None,
        include_eval: bool = False,
    ) -> list[dict[str, Any]]:
        statement = self._filter_requests(
            select(RequestRow),
            RequestRow,
            eval_run_id=eval_run_id,
            include_eval=include_eval,
        )
        with Session(self.engine) as session:
            rows = list(session.scalars(statement))

        grouped: dict[str, dict[str, Any]] = {}
        for row in rows:
            item = grouped.setdefault(
                row.strategy,
                {
                    "strategy": row.strategy,
                    "requests": 0,
                    "successful_requests": 0,
                    "fallback_requests": 0,
                    "cache_hits": 0,
                    "avg_latency_ms": None,
                    "_latencies": [],
                },
            )
            item["requests"] += 1
            item["successful_requests"] += int(row.status == 200)
            item["fallback_requests"] += int(bool(row.fallback_used))
            item["cache_hits"] += int(bool(row.cache_hit))
            if not row.cache_hit:
                item["_latencies"].append(float(row.latency_ms))

        result = []
        for item in grouped.values():
            latencies = item.pop("_latencies")
            item["avg_latency_ms"] = sum(latencies) / len(latencies) if latencies else None
            result.append(item)
        return sorted(result, key=lambda item: item["strategy"])

    def reliability(
        self,
        *,
        eval_run_id: str | None = None,
        include_eval: bool = False,
    ) -> dict[str, Any]:
        overview = self.overview(eval_run_id=eval_run_id, include_eval=include_eval)
        by_strategy = self.by_strategy(eval_run_id=eval_run_id, include_eval=include_eval)
        total = overview["requests"]
        success = overview["status_counts"].get("200", 0)
        return {
            "requests": total,
            "successful_requests": success,
            "success_rate": (success / total) if total else None,
            "status_counts": overview["status_counts"],
            "fallback_requests": sum(item["fallback_requests"] for item in by_strategy),
            "cache_hits": overview["cache_hits"],
            "p95_latency_ms": overview["p95_latency_ms"],
            "latency_basis": overview["latency_basis"],
        }

    # ---------------- evaluation (Phase 7a) ----------------

    @staticmethod
    def _validate_run_id(run_id: str) -> str:
        if not RUN_ID_PATTERN.fullmatch(str(run_id)):
            raise ValueError("run_id must match ^[A-Za-z0-9_-]{1,64}$")
        return str(run_id)

    @staticmethod
    def _validate_status(status: str, field_name: str) -> str:
        if status not in VALID_EVAL_STATUSES:
            raise ValueError(f"{field_name} must be one of {sorted(VALID_EVAL_STATUSES)}")
        return status

    @staticmethod
    def _run_dict(row: EvalRunRow) -> dict[str, Any]:
        return {
            "run_id": row.run_id,
            "strategy": row.strategy,
            "dataset_name": row.dataset_name,
            "dataset_sha256": row.dataset_sha256,
            "planned_cases": row.planned_cases,
            "started_at": row.started_at,
            "completed_at": row.completed_at,
        }

    @staticmethod
    def _result_dict(row: EvalResultRow) -> dict[str, Any]:
        return {
            "id": row.id,
            "run_id": row.run_id,
            "test_case_id": row.test_case_id,
            "request_id": row.request_id,
            "strategy": row.strategy,
            "category": row.category,
            "expected_category": row.expected_category,
            "router_category": row.router_category,
            "rule_passed": bool(row.rule_passed),
            "required_fact_score": float(row.required_fact_score),
            "tool_correct": bool(row.tool_correct) if row.tool_correct is not None else None,
            "args_correct": bool(row.args_correct) if row.args_correct is not None else None,
            "judge_verdict": row.judge_verdict,
            "judge_score": float(row.judge_score) if row.judge_score is not None else None,
            "final_status": row.final_status,
            "reason": row.reason,
            "answer_excerpt": row.answer_excerpt,
            "human_status": row.human_status,
            "human_note": row.human_note,
            "created_at": row.created_at,
        }

    def create_run(
        self,
        *,
        run_id: str,
        strategy: str,
        dataset_name: str,
        dataset_sha256: str,
        planned_cases: int,
        started_at: str | None = None,
    ) -> dict[str, Any]:
        """Insert one eval run. Run IDs are unique and pattern-checked."""
        self._validate_run_id(run_id)
        if not SHA256_PATTERN.fullmatch(str(dataset_sha256)):
            raise ValueError("dataset_sha256 must be a 64-character hex digest")
        if int(planned_cases) < 0:
            raise ValueError("planned_cases must be >= 0")
        row = EvalRunRow(
            run_id=str(run_id),
            strategy=str(strategy),
            dataset_name=str(dataset_name),
            dataset_sha256=str(dataset_sha256),
            planned_cases=int(planned_cases),
            started_at=started_at or _now_iso(),
        )
        with Session(self.engine) as session, session.begin():
            session.add(row)
            session.flush()
            return self._run_dict(row)

    def save_result(
        self,
        *,
        run_id: str,
        test_case_id: str,
        strategy: str,
        category: str,
        expected_category: str,
        rule_passed: bool,
        required_fact_score: float,
        final_status: str,
        request_id: str | None = None,
        router_category: str | None = None,
        tool_correct: bool | None = None,
        args_correct: bool | None = None,
        judge_verdict: str | None = None,
        judge_score: float | None = None,
        reason: str | None = None,
        answer_excerpt: str | None = None,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        """Insert or update one result by (run_id, test_case_id)."""
        self._validate_run_id(run_id)
        self._validate_status(final_status, "final_status")
        data: dict[str, Any] = {
            "run_id": str(run_id),
            "test_case_id": str(test_case_id),
            "request_id": request_id,
            "strategy": str(strategy),
            "category": str(category),
            "expected_category": str(expected_category),
            "router_category": router_category,
            "rule_passed": int(bool(rule_passed)),
            "required_fact_score": float(required_fact_score),
            "tool_correct": None if tool_correct is None else int(bool(tool_correct)),
            "args_correct": None if args_correct is None else int(bool(args_correct)),
            "judge_verdict": judge_verdict,
            "judge_score": judge_score,
            "final_status": final_status,
            "reason": _cap(reason, 500),
            # Synthetic dataset answer excerpt only; never real user text.
            "answer_excerpt": _cap(answer_excerpt, 1000),
            "created_at": created_at or _now_iso(),
        }
        with Session(self.engine) as session, session.begin():
            row = session.scalar(
                select(EvalResultRow).where(
                    EvalResultRow.run_id == data["run_id"],
                    EvalResultRow.test_case_id == data["test_case_id"],
                )
            )
            if row is None:
                row = EvalResultRow(**data)
                session.add(row)
            else:
                for key, value in data.items():
                    if key != "created_at":
                        setattr(row, key, value)
            session.flush()
            return self._result_dict(row)

    def results_for_run(self, run_id: str) -> list[dict[str, Any]]:
        statement = (
            select(EvalResultRow)
            .where(EvalResultRow.run_id == str(run_id))
            .order_by(EvalResultRow.test_case_id)
        )
        with Session(self.engine) as session:
            return [self._result_dict(row) for row in session.scalars(statement)]

    def list_eval_runs(self) -> list[dict[str, Any]]:
        """Return evaluation-run metadata for read-only dashboard selection."""
        statement = select(EvalRunRow).order_by(EvalRunRow.started_at.desc(), EvalRunRow.id.desc())
        with Session(self.engine) as session:
            return [self._run_dict(row) for row in session.scalars(statement)]

    def completed_case_ids(self, run_id: str) -> list[str]:
        statement = select(EvalResultRow.test_case_id).where(
            EvalResultRow.run_id == str(run_id),
            EvalResultRow.final_status.is_not(None),
        )
        with Session(self.engine) as session:
            return list(session.scalars(statement))

    def set_human_status(self, run_id: str, case_id: str, status: str, note: str | None = None) -> dict[str, Any]:
        self._validate_status(status, "human_status")
        with Session(self.engine) as session, session.begin():
            row = session.scalar(
                select(EvalResultRow).where(
                    EvalResultRow.run_id == str(run_id),
                    EvalResultRow.test_case_id == str(case_id),
                )
            )
            if row is None:
                raise ValueError(f"No eval result for run_id={run_id!r}, test_case_id={case_id!r}")
            row.human_status = status
            row.human_note = note
            session.flush()
            return self._result_dict(row)

    def complete_run(self, run_id: str, completed_at: str | None = None) -> dict[str, Any]:
        with Session(self.engine) as session, session.begin():
            row = session.scalar(select(EvalRunRow).where(EvalRunRow.run_id == str(run_id)))
            if row is None:
                raise ValueError(f"No eval run with run_id={run_id!r}")
            row.completed_at = completed_at or _now_iso()
            session.flush()
            return self._run_dict(row)

    def record_llm_call(self, row: dict[str, Any]) -> int:
        """Store one safe LLM call row (used by the judge, purpose='judge')."""
        allowed = {column.name for column in LlmCallRow.__table__.columns}
        unknown = sorted(set(row) - allowed)
        if unknown:
            raise ValueError(f"Unknown llm_calls fields: {unknown}")
        with Session(self.engine) as session, session.begin():
            call = LlmCallRow(**row)
            session.add(call)
            session.flush()
            return int(call.id)
