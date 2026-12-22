"""Compare Phase 7b runs from SQLite metadata and saved eval results."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from app.evaluation.scoring import apply_human_override
from app.evaluation.stats import nearest_rank, pass_rate, wilson_interval
from app.monitoring.cost import estimate_call_cost, load_prices

from eval._common import (
    RESULTS_DIR,
    SCORING_FILES,
    Emit,
    create_repository,
    get_eval_run,
    load_meta,
    resolve_price_file,
    sha256_files,
)

CAUTION = (
    "n is small, intervals overlap, costs are estimates from flat per-token prices, "
    "results come from one run."
)
ROUTER_NOTE = (
    "Classifier rules were tuned on dev.json, so dev accuracy is not an estimate; "
    "the test.json figure is the held-out result."
)
STATUSES = ("PASS", "FAIL", "NEEDS_REVIEW", "ERROR")
CATEGORY_ORDER = ("simple", "medium", "complex", "agent")
UNKNOWN = "unknown"


@dataclass
class CostBlock:
    calls: int
    input_tokens: int
    output_tokens: int
    cost: float | None
    missing_models: list[str]

    @property
    def text(self) -> str:
        if self.cost is None:
            models = ", ".join(sorted(set(self.missing_models))) or UNKNOWN
            return f"N/A (missing prices for: {models})"
        return f"{self.cost:.6f}"


def _pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value * 100:.1f}%"


def _interval(bounds: tuple[float, float] | None) -> str:
    if bounds is None:
        return "N/A"
    return f"{bounds[0] * 100:.1f}%–{bounds[1] * 100:.1f}%"


def _effective_status(result: dict[str, Any]) -> str:
    return apply_human_override(str(result["final_status"]), result.get("human_status"))


def _status_counts(results: list[dict[str, Any]]) -> tuple[dict[str, int], int]:
    counts = {status: 0 for status in STATUSES}
    overridden = 0
    for result in results:
        counts[_effective_status(result)] += 1
        if result.get("human_status") is not None:
            overridden += 1
    return counts, overridden


def _summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    counts, overridden = _status_counts(results)
    denominator = len(results) - counts["ERROR"]
    rate = pass_rate(counts["PASS"], denominator) if denominator else None
    optimistic = pass_rate(counts["PASS"] + counts["NEEDS_REVIEW"], denominator) if denominator else None
    interval = wilson_interval(counts["PASS"], denominator) if denominator else None
    return {
        "counts": counts,
        "overridden": overridden,
        "total": len(results),
        "denominator": denominator,
        "rate": rate,
        "interval": interval,
        "optimistic": optimistic,
    }


def _by_category(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        grouped[str(result["category"])].append(result)
    output: dict[str, dict[str, Any]] = {}
    for category in CATEGORY_ORDER:
        rows = grouped.get(category, [])
        if not rows:
            continue
        counts, _ = _status_counts(rows)
        denominator = len(rows) - counts["ERROR"]
        output[category] = {
            "total": len(rows),
            "counts": counts,
            "rate": pass_rate(counts["PASS"], denominator) if denominator else None,
        }
    return output


def _agent_accuracy(results: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [result for result in results if result["category"] == "agent"]
    tool_rows = [row for row in rows if row.get("tool_correct") is not None]
    arg_rows = [row for row in rows if row.get("args_correct") is not None]
    return {
        "total": len(rows),
        "tool": pass_rate(sum(1 for row in tool_rows if row["tool_correct"]), len(tool_rows)),
        "tool_n": len(tool_rows),
        "args": pass_rate(sum(1 for row in arg_rows if row["args_correct"]), len(arg_rows)),
        "args_n": len(arg_rows),
    }


def _latency(requests: list[dict[str, Any]]) -> dict[str, Any]:
    values = [
        float(row["latency_ms"])
        for row in requests
        if not row.get("cache_hit") and row.get("latency_ms") is not None
    ]
    if not values:
        return {"n": 0, "avg": None, "min": None, "max": None, "p50": None, "p95": None}
    return {
        "n": len(values),
        "avg": sum(values) / len(values),
        "min": min(values),
        "max": max(values),
        "p50": nearest_rank(values, 0.50),
        "p95": nearest_rank(values, 0.95),
    }


def _cost_block(calls: list[dict[str, Any]], prices: dict[str, Any], *, judge: bool) -> CostBlock:
    selected = [call for call in calls if (call.get("purpose") == "judge") is judge]
    ok = [call for call in selected if call.get("status") == "ok"]
    missing: list[str] = []
    costs: list[float] = []
    for call in ok:
        model = str(call.get("model") or UNKNOWN)
        estimate, price_missing = estimate_call_cost(
            model=model,
            input_tokens=call.get("input_tokens"),
            output_tokens=call.get("output_tokens"),
            prices=prices,
        )
        if price_missing or call.get("price_missing") or estimate is None:
            missing.append(model)
        else:
            costs.append(float(estimate))
    return CostBlock(
        calls=len(selected),
        input_tokens=sum(int(call.get("input_tokens") or 0) for call in ok),
        output_tokens=sum(int(call.get("output_tokens") or 0) for call in ok),
        cost=sum(costs) if not missing else None,
        missing_models=missing,
    )


def _combined_cost(answer: CostBlock, judge: CostBlock) -> CostBlock:
    missing = answer.missing_models + judge.missing_models
    cost = None if missing or answer.cost is None or judge.cost is None else answer.cost + judge.cost
    return CostBlock(
        calls=answer.calls + judge.calls,
        input_tokens=answer.input_tokens + judge.input_tokens,
        output_tokens=answer.output_tokens + judge.output_tokens,
        cost=cost,
        missing_models=missing,
    )


def _notional_flag(settings: Any, prices: dict[str, Any] | None) -> bool:
    """Read the top-level `notional` boolean from prices.json (not a model price)."""
    if prices is not None:
        return bool(prices.get("notional", False))
    try:
        data = json.loads(resolve_price_file(settings).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return bool(data.get("notional", False)) if isinstance(data, dict) else False


def _collect_run(
    *,
    run_id: str,
    repository: Any,
    meta: dict[str, Any] | None,
    prices: dict[str, Any],
) -> dict[str, Any]:
    results = repository.results_for_run(run_id)
    all_requests = repository.history(limit=100_000, eval_run_id=run_id)
    linked_ids = {str(row["request_id"]) for row in results if row.get("request_id")}
    requests = [row for row in all_requests if str(row["request_id"]) in linked_ids]
    unlinked_requests = [row for row in all_requests if str(row["request_id"]) not in linked_ids]

    def _calls_for(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        collected: list[dict[str, Any]] = []
        for request in rows:
            detail = repository.get_request(str(request["request_id"]))
            collected.extend(detail["llm_calls"] if detail else [])
        return collected

    calls = _calls_for(requests)
    unlinked_calls = _calls_for(unlinked_requests)
    answer = _cost_block(calls, prices, judge=False)
    judge = _cost_block(calls, prices, judge=True)
    unlinked_cost = _combined_cost(
        _cost_block(unlinked_calls, prices, judge=False),
        _cost_block(unlinked_calls, prices, judge=True),
    )
    db_run = get_eval_run(repository, run_id)
    strategy = str(meta.get("strategy") if meta else (db_run or {}).get("strategy") or UNKNOWN)
    return {
        "run_id": run_id,
        "meta": meta or {},
        "db_run": db_run,
        "results": results,
        "requests": requests,
        "unlinked_requests": unlinked_requests,
        "calls": calls,
        "strategy": strategy,
        "summary": _summary(results),
        "by_category": _by_category(results),
        "agent": _agent_accuracy(results),
        "latency": _latency(requests),
        "answer_cost": answer,
        "judge_cost": judge,
        "total_cost": _combined_cost(answer, judge),
        "unlinked_cost": unlinked_cost,
    }


def _paired(first: dict[str, Any], second: dict[str, Any]) -> dict[str, int]:
    left = {row["test_case_id"]: _effective_status(row) for row in first["results"]}
    right = {row["test_case_id"]: _effective_status(row) for row in second["results"]}
    counts = {"both_pass": 0, "only_a": 0, "only_b": 0, "both_fail": 0}
    for case_id in sorted(set(left) & set(right)):
        a_status, b_status = left[case_id], right[case_id]
        if a_status == "ERROR" and b_status == "ERROR":
            continue
        a_pass, b_pass = a_status == "PASS", b_status == "PASS"
        if a_pass and b_pass:
            counts["both_pass"] += 1
        elif a_pass:
            counts["only_a"] += 1
        elif b_pass:
            counts["only_b"] += 1
        else:
            counts["both_fail"] += 1
    return counts


def _cost_comparison(routed: dict[str, Any] | None, baseline: dict[str, Any] | None) -> str:
    if routed is None or baseline is None:
        return "N/A (missing prices)"
    routed_cost = routed["total_cost"].cost
    baseline_cost = baseline["total_cost"].cost
    if routed_cost is None or baseline_cost is None:
        return "N/A (missing prices)"
    if baseline_cost <= 0:
        return "N/A (zero baseline cost)"
    reduction = (baseline_cost - routed_cost) / baseline_cost * 100.0
    return f"{reduction:.1f}%"


def _write_per_case(out_path: Path, runs: list[dict[str, Any]]) -> None:
    columns = [
        "run_id",
        "case_id",
        "category",
        "status",
        "human_status",
        "rule_passed",
        "required_fact_score",
        "tool_correct",
        "args_correct",
        "judge_verdict",
        "reason",
        "answer_excerpt",
    ]
    destination = out_path.parent / "per_case.csv"
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for run in runs:
            for result in run["results"]:
                writer.writerow(
                    {
                        "run_id": run["run_id"],
                        "case_id": result["test_case_id"],
                        "category": result["category"],
                        "status": _effective_status(result),
                        "human_status": result.get("human_status") or "",
                        "rule_passed": bool(result["rule_passed"]),
                        "required_fact_score": f"{float(result['required_fact_score']):.3f}",
                        "tool_correct": "" if result.get("tool_correct") is None else bool(result["tool_correct"]),
                        "args_correct": "" if result.get("args_correct") is None else bool(result["args_correct"]),
                        "judge_verdict": result.get("judge_verdict") or "",
                        "reason": result.get("reason") or "",
                        "answer_excerpt": result.get("answer_excerpt") or "",
                    }
                )


def _build(
    run_ids: Sequence[str],
    *,
    repository: Any,
    settings: Any,
    results_dir: str | Path,
    out: Path | None,
    allow_incomplete: bool,
    allow_config_mismatch: bool,
    prices: dict[str, Any] | None,
    today: str | None,
) -> tuple[str, list[dict[str, Any]]]:
    ids = [str(value).strip() for value in run_ids if str(value).strip()]
    if not ids:
        raise ValueError("--runs must include at least one run id")
    if len(set(ids)) != len(ids):
        raise ValueError("--runs contains duplicate run ids")

    price_map = prices if prices is not None else load_prices(str(resolve_price_file(settings)))
    metas = {run_id: load_meta(run_id, results_dir) for run_id in ids}
    dataset_hashes = {
        run_id: str(meta.get("dataset_sha256") or UNKNOWN) for run_id, meta in metas.items() if meta
    }
    known_hashes = {value for value in dataset_hashes.values() if value != UNKNOWN}
    if len(known_hashes) > 1:
        raise ValueError("runs use different dataset_sha256 values; refusing to compare")

    classifier_hashes = {str(meta["classifier_sha256"]) for meta in metas.values() if meta and meta.get("classifier_sha256")}
    price_hashes = {str(meta["prices_sha256"]) for meta in metas.values() if meta and meta.get("prices_sha256")}
    scoring_hashes = {str(meta["scoring_sha256"]) for meta in metas.values() if meta and meta.get("scoring_sha256")}
    current_scoring_hash = sha256_files(SCORING_FILES)
    missing_scoring_hash = any(
        meta is None or not meta.get("scoring_sha256")
        for meta in metas.values()
    )
    config_mismatch = (
        len(classifier_hashes) > 1
        or len(price_hashes) > 1
        or len(scoring_hashes) > 1
        or missing_scoring_hash
        or bool(scoring_hashes and scoring_hashes != {current_scoring_hash})
    )
    if config_mismatch and not allow_config_mismatch:
        raise ValueError(
            "runs used different classifier.py, prices.json or scoring hashes "
            "(rules.py, scoring.py, judge.py); use --allow-config-mismatch"
        )

    runs = [
        _collect_run(run_id=run_id, repository=repository, meta=metas[run_id], prices=price_map)
        for run_id in ids
    ]
    incomplete = [
        run["run_id"]
        for run in runs
        if run["db_run"] is None
        or run["db_run"].get("completed_at") is None
        or len(run["results"]) < int((run["db_run"] or {}).get("planned_cases", 0))
        or any(row["final_status"] == "ERROR" for row in run["results"])
    ]
    if incomplete and not allow_incomplete:
        raise ValueError(f"incomplete runs: {', '.join(incomplete)}; use --allow-incomplete")

    labels: list[str] = []
    if incomplete:
        labels.append("INCOMPLETE")
    if config_mismatch:
        labels.append("MISMATCHED")
    warnings = [
        f"missing meta file for {run_id}" for run_id, meta in metas.items() if meta is None
    ]
    for run in runs:
        models = run["meta"]
        judge = str(models.get("MODEL_JUDGE") or "")
        if judge and any(
            judge == str(models.get(key) or "")
            for key in ("MODEL_SIMPLE", "MODEL_MEDIUM", "MODEL_COMPLEX")
        ):
            warnings.append(f"MODEL_JUDGE is also a tested model in {run['run_id']}")

    lines: list[str] = []
    lines.append("# Evaluation comparison")
    lines.append("")
    lines.append(f"Date: {today or datetime.now(timezone.utc).date().isoformat()}")
    lines.append(f"Run ids: {', '.join(ids)}")
    dataset_label = next(iter(known_hashes)) if len(known_hashes) == 1 else UNKNOWN
    lines.append(f"Dataset SHA-256: {dataset_label}")
    lines.append(f"Report status: {', '.join(labels) or 'COMPLETE'}")
    commits = sorted({str(run["meta"].get("git_commit") or UNKNOWN) for run in runs})
    lines.append(f"Git commit: {', '.join(commits)}")
    lines.append(f"Caution: {CAUTION}")
    lines.append(
        "Prices in prices.json are NOTIONAL paid-tier list prices for comparison only "
        "if the file says so, otherwise zero"
    )
    lines.append(f"Prices notional: {_notional_flag(settings, prices)}")
    for warning in warnings:
        lines.append(f"WARNING: {warning}")
    lines.append("")
    lines.append("## Models from meta files")
    for run in runs:
        meta = run["meta"]
        lines.append(
            f"- {run['run_id']}: simple={meta.get('MODEL_SIMPLE', UNKNOWN)}, "
            f"medium={meta.get('MODEL_MEDIUM', UNKNOWN)}, "
            f"complex={meta.get('MODEL_COMPLEX', UNKNOWN)}, "
            f"judge={meta.get('MODEL_JUDGE', UNKNOWN)}"
        )
    lines.append("")

    lines.append("## Per strategy")
    lines.append("| Run | Strategy | Total | PASS | FAIL | NEEDS_REVIEW | ERROR | Pass rate | Wilson 95% | Optimistic bound | Human overrides |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|")
    for run in runs:
        summary = run["summary"]
        counts = summary["counts"]
        lines.append(
            f"| {run['run_id']} | {run['strategy']} | {summary['total']} | {counts['PASS']} | "
            f"{counts['FAIL']} | {counts['NEEDS_REVIEW']} | {counts['ERROR']} | "
            f"{_pct(summary['rate'])} | {_interval(summary['interval'])} | "
            f"{_pct(summary['optimistic'])} | {summary['overridden']} |"
        )
    lines.append("")
    lines.append("Pass rate = PASS / (total - ERROR). The optimistic bound treats every NEEDS_REVIEW as PASS. Human status overrides the final status.")
    lines.append("")

    lines.append("## Pass rate by category")
    lines.append("| Run | Category | Total | PASS | FAIL | NEEDS_REVIEW | ERROR | Pass rate |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for run in runs:
        for category, data in run["by_category"].items():
            counts = data["counts"]
            lines.append(
                f"| {run['run_id']} | {category} | {data['total']} | {counts['PASS']} | "
                f"{counts['FAIL']} | {counts['NEEDS_REVIEW']} | {counts['ERROR']} | "
                f"{_pct(data['rate'])} |"
            )
    lines.append("")

    lines.append("## Agent cases")
    lines.append("| Run | Agent cases | Tool accuracy | Argument accuracy |")
    lines.append("|---|---:|---:|---:|")
    for run in runs:
        agent = run["agent"]
        lines.append(
            f"| {run['run_id']} | {agent['total']} | {_pct(agent['tool'])} (n={agent['tool_n']}) | "
            f"{_pct(agent['args'])} (n={agent['args_n']}) |"
        )
    lines.append("")

    lines.append("## Latency (non-cache requests, ms)")
    lines.append("| Run | n | Average | Min | Max | P50 | P95 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for run in runs:
        latency = run["latency"]
        values = [
            latency["avg"],
            latency["min"],
            latency["max"],
            latency["p50"],
            latency["p95"],
        ]
        rendered = [ UNKNOWN if value is None else f"{float(value):.1f}" for value in values ]
        lines.append(
            f"| {run['run_id']} | {latency['n']} | " + " | ".join(rendered) + " |"
        )
    lines.append("")
    for run in runs:
        unlinked = run["unlinked_requests"]
        lines.append(
            f"Retried or failed attempts ({run['run_id']}): {len(unlinked)} requests, "
            f"cost {run['unlinked_cost'].text}"
        )
    lines.append("")

    lines.append("## Tokens and estimated cost")
    lines.append("| Run | Call type | Calls | Input tokens | Output tokens | Estimated cost |")
    lines.append("|---|---|---:|---:|---:|---|")
    for run in runs:
        for label, block in (
            ("ANSWER", run["answer_cost"]),
            ("JUDGE", run["judge_cost"]),
            ("TOTAL", run["total_cost"]),
        ):
            lines.append(
                f"| {run['run_id']} | {label} | {block.calls} | {block.input_tokens} | "
                f"{block.output_tokens} | {block.text} |"
            )
    lines.append("")
    lines.append("| Run | Cost per passed case |")
    lines.append("|---|---:|")
    for run in runs:
        passed = run["summary"]["counts"]["PASS"]
        cost = run["total_cost"].cost
        if cost is None or passed == 0:
            value = "N/A (missing prices)" if cost is None else "N/A (no passed cases)"
        else:
            value = f"{cost / passed:.6f}"
        lines.append(f"| {run['run_id']} | {value} |")
    lines.append("")

    auto_runs = [run for run in runs if run["strategy"] == "auto"]
    lines.append("## Auto runs: routing")
    lines.append(ROUTER_NOTE)
    if not auto_runs:
        lines.append("No auto runs in this comparison.")
    for run in auto_runs:
        distribution = Counter(str(row.get("final_model") or UNKNOWN) for row in run["requests"])
        fallback_count = sum(1 for row in run["requests"] if row.get("fallback_used"))
        retry_count = sum(
            1
            for call in run["calls"]
            if call.get("purpose") != "judge" and int(call.get("attempt") or 1) > 1
        )
        lines.append(f"### {run['run_id']}")
        lines.append(
            "Model distribution: "
            + (", ".join(f"{model}={count}" for model, count in sorted(distribution.items())) or "none")
        )
        lines.append(f"Fallback count: {fallback_count}; retry count: {retry_count}")
        confusion: Counter = Counter()
        router_total = 0
        router_matches = 0
        for result in run["results"]:
            expected = str(result["expected_category"])
            actual = str(result.get("router_category") or UNKNOWN)
            if expected not in ("simple", "medium", "complex"):
                continue
            router_total += 1
            confusion[(expected, actual)] += 1
            if expected == actual:
                router_matches += 1
        lines.append(f"Router accuracy: {_pct(pass_rate(router_matches, router_total))} (n={router_total})")
        lines.append("Confusion table (expected rows, router columns): simple | medium | complex")
        for expected in ("simple", "medium", "complex"):
            cells = [str(confusion[(expected, actual)]) for actual in ("simple", "medium", "complex")]
            lines.append(f"- {expected}: {' | '.join(cells)}")
    lines.append("")

    by_strategy = {run["strategy"]: run for run in runs}
    lines.append("## Paired comparisons")
    lines.append("NEEDS_REVIEW counts as not passing in these paired counts.")
    for routed, baseline in (("auto", "strong"), ("auto", "cheap")):
        first, second = by_strategy.get(routed), by_strategy.get(baseline)
        label = f"{routed} vs {baseline}"
        if first is None or second is None:
            lines.append(f"- {label}: N/A (run missing)")
            continue
        counts = _paired(first, second)
        lines.append(
            f"- {label}: both pass={counts['both_pass']}, only {routed} passes={counts['only_a']}, "
            f"only {baseline} passes={counts['only_b']}, both fail={counts['both_fail']}"
        )
    lines.append("")

    lines.append("## Cost comparison (baseline: strong)")
    strong = by_strategy.get("strong")
    for routed in ("auto", "cheap"):
        candidate = by_strategy.get(routed)
        cost_reduction = _cost_comparison(candidate, strong)
        if candidate is None or strong is None:
            pass_diff = "N/A (run missing)"
        elif candidate["total_cost"].cost is None or strong["total_cost"].cost is None:
            pass_diff = "N/A (missing prices)"
        elif cost_reduction.startswith("N/A"):
            pass_diff = "N/A (cost comparison unavailable)"
        else:
            candidate_rate = candidate["summary"]["rate"]
            strong_rate = strong["summary"]["rate"]
            if candidate_rate is None or strong_rate is None:
                pass_diff = "N/A"
            else:
                pass_diff = f"{(candidate_rate - strong_rate) * 100:.1f} percentage points"
        lines.append(
            f"- {routed} vs strong: cost reduction={cost_reduction}; "
            f"pass-rate difference={pass_diff}"
        )
    lines.append(f"- Caution: {CAUTION}")
    lines.append("")

    lines.append("## Failed and NEEDS_REVIEW cases")
    lines.append("| Run | Case | Status | Reason | Answer excerpt |")
    lines.append("|---|---|---|---|---|")
    for run in runs:
        for result in run["results"]:
            status = _effective_status(result)
            if status not in ("FAIL", "NEEDS_REVIEW"):
                continue
            reason = str(result.get("reason") or "").replace("|", "\\|").replace("\n", " ")
            excerpt = str(result.get("answer_excerpt") or "").replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {run['run_id']} | {result['test_case_id']} | {status} | {reason} | {excerpt} |"
            )
    lines.append("")

    if out is not None:
        _write_per_case(Path(out), runs)
    return "\n".join(lines), runs


def build_report(
    run_ids: Sequence[str],
    *,
    repository: Any,
    settings: Any,
    results_dir: str | Path = RESULTS_DIR,
    out: Path | None = None,
    allow_incomplete: bool = False,
    allow_config_mismatch: bool = False,
    prices: dict[str, Any] | None = None,
    today: str | None = None,
) -> str:
    markdown, _ = _build(
        run_ids,
        repository=repository,
        settings=settings,
        results_dir=results_dir,
        out=out,
        allow_incomplete=allow_incomplete,
        allow_config_mismatch=allow_config_mismatch,
        prices=prices,
        today=today,
    )
    return markdown


def main(
    argv: Sequence[str] | None = None,
    *,
    repository: Any | None = None,
    settings: Any | None = None,
    results_dir: str | Path | None = None,
    emit: Emit | None = None,
) -> int:
    from app.config import Settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, help="comma-separated run ids")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "comparison.md")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--allow-config-mismatch", action="store_true")
    args = parser.parse_args(argv)
    emit = emit or print
    settings = settings or Settings()
    out = Path(args.out)
    try:
        markdown = build_report(
            [value.strip() for value in args.runs.split(",")],
            repository=repository or create_repository(settings),
            settings=settings,
            results_dir=str(results_dir or RESULTS_DIR),
            out=out,
            allow_incomplete=args.allow_incomplete,
            allow_config_mismatch=args.allow_config_mismatch,
        )
    except ValueError as exc:
        emit(f"ERROR: {exc}")
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(markdown, encoding="utf-8")
    emit(f"Wrote {out} and {out.parent / 'per_case.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
