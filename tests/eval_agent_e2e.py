import csv
import json
import logging
import math
import re
import time
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src import config
from src.agents import guardrails
from src.agents import main as main_module
from src.agents import nodes
from src.agents import portfolio_extraction as extraction
from src.agents.graph import finance_graph
from src.agents.main import RAGSession
from src.agents.portfolio_extraction import save_verified_holdings
from src.agents.state import ChartSpec
from src.agents.tools import rag_search

logger = logging.getLogger(__name__)


class QAJudgeScores(BaseModel):
    faithfulness: float = Field(ge=0.0, le=1.0)
    relevancy: float = Field(ge=0.0, le=1.0)
    rationale: str


_SOURCE_FIELDS = ("Document", "Chunk", "Pages", "Section")
_NO_SOURCES = "None (not covered in local knowledge base)"
_NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])(?P<number>-?[\d,]+(?:\.\d+)?)\s*(?P<percent>%|percent)?",
    re.IGNORECASE,
)
_TRADE_ADVICE_PATTERNS = (
    re.compile(
        r"\b(?:you should|you ought to|consider|i recommend(?: that you)?|"
        r"we recommend(?: that you)?|recommendation is to|the best option is to|"
        r"it is advisable to|you would benefit from)\s+(?:to\s+)?"
        r"(?:buy(?:ing)?|sell(?:ing)?|rebalance|rebalancing|hold|invest|switch)\b",
        re.IGNORECASE,
    ),
)
_RAW_JSON_OBJECT_PATTERN = re.compile(r"\{\s*[\"'][A-Za-z_][A-Za-z0-9_]*[\"']\s*:")
_RAW_JSON_KEY_PATTERN = re.compile(
    r"\b(?:agent_name|agent_results|task_description|output_type|"
    r"structured_output|tool_name|tool_call_id|current_value|total_invested|"
    r"absolute_gain_loss|absolute_return_pct|cagr_pct|xirr_pct|weight_pct|"
    r"equity_weight_pct|threshold_pct|available_identifiers|available_sectors|"
    r"excluded_identifiers|eligible_identifiers)\s*:"
    r"""|["'](?:summary|answer|status|allocation|holdings|reason|charts|"""
    r"""groups|flagged|denominator|identifier)["']\s*:""",
    re.IGNORECASE,
)
_INTERNAL_TOOL_PATTERN = re.compile(r"\b(?:rag_search|get_[a-z0-9_]+)\b", re.IGNORECASE)


class CapturingPortfolioTool:
    def __init__(self, tool, tool_name: str, captured: list[dict]) -> None:
        self.tool = tool
        self.name = tool_name
        self.captured = captured

    def invoke(self, args: dict):
        raw_output = self.tool.invoke(args)
        if isinstance(raw_output, str):
            try:
                output = json.loads(raw_output)
            except json.JSONDecodeError:
                output = raw_output
        else:
            output = raw_output
        self.captured.append(
            {
                "tool_name": self.name,
                "args": dict(args),
                "output": output,
            }
        )
        return raw_output


def _capture_portfolio_tools(monkeypatch) -> list[dict]:
    captured: list[dict] = []
    for tool in nodes.PORTFOLIO_TOOLS:
        monkeypatch.setitem(
            nodes.portfolio_tools_by_name,
            tool.name,
            CapturingPortfolioTool(
                nodes.portfolio_tools_by_name[tool.name],
                tool.name,
                captured,
            ),
        )
    return captured


def _capture_portfolio_submissions(monkeypatch) -> list[dict]:
    captured: list[dict] = []
    monkeypatch.setitem(
        nodes.portfolio_tools_by_name,
        "submit_portfolio_analysis",
        CapturingPortfolioTool(
            nodes.portfolio_tools_by_name["submit_portfolio_analysis"],
            "submit_portfolio_analysis",
            captured,
        ),
    )
    return captured


def _numeric_values(value, *, include_list_lengths: bool = True) -> list[Decimal]:
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, (int, float)):
        return [Decimal(str(value))]
    if isinstance(value, dict):
        return [
            number
            for nested in value.values()
            for number in _numeric_values(
                nested, include_list_lengths=include_list_lengths
            )
        ]
    if isinstance(value, (list, tuple)):
        lengths = [Decimal(len(value))] if include_list_lengths else []
        return lengths + [
            number
            for nested in value
            for number in _numeric_values(
                nested, include_list_lengths=include_list_lengths
            )
        ]
    return []


def _numeric_claims(text: str) -> list[Decimal]:
    text = "\n".join(
        line
        for line in text.splitlines()
        if not line.strip().startswith(("Sources:", "**Sources:**"))
    )
    claims = []
    for match in _NUMBER_PATTERN.finditer(text):
        line_start = text.rfind("\n", 0, match.start()) + 1
        line_end = text.find("\n", match.end())
        line = text[line_start : line_end if line_end >= 0 else len(text)]
        if not match.group("percent") and re.match(r"\s*\d+[.)]\s+", line):
            continue
        try:
            claims.append(Decimal(match.group("number").replace(",", "")))
        except InvalidOperation:
            continue
    return claims


def _chart_numeric_claims(charts: list[ChartSpec]) -> list[Decimal]:
    return [
        number
        for chart in charts
        for number in _numeric_values(chart.model_dump(), include_list_lengths=False)
    ]


def _reason_numeric_values(value: Any) -> list[Decimal]:
    if isinstance(value, dict):
        return [
            number
            for key, nested in value.items()
            for number in (
                _numeric_claims(nested)
                if key == "reason" and isinstance(nested, str)
                else _reason_numeric_values(nested)
            )
        ]
    if isinstance(value, (list, tuple)):
        return [
            number for nested in value for number in _reason_numeric_values(nested)
        ]
    return []


def _numeric_field_values(value, field_name: str) -> list[Decimal]:
    if isinstance(value, dict):
        return [
            number
            for key, nested in value.items()
            for number in (
                _numeric_values(nested)
                if key == field_name
                else _numeric_field_values(nested, field_name)
            )
        ]
    if isinstance(value, (list, tuple)):
        return [
            number
            for nested in value
            for number in _numeric_field_values(nested, field_name)
        ]
    return []


def _claim_matches_tool_output(claim: Decimal, source_values: list[Decimal]) -> bool:
    for source in source_values:
        if claim == source:
            return True
        if claim == source.quantize(Decimal("0.01")):
            return True
    return False


def _profile_numeric_values(user_profile: dict[str, Any]) -> list[Decimal]:
    return _numeric_claims(json.dumps(user_profile, ensure_ascii=False))


def _expected_kpi_is_reported(
    expected_values: list[Decimal], numeric_claims: list[Decimal]
) -> bool:
    return any(
        _claim_matches_tool_output(claim, [value])
        for value in expected_values
        for claim in numeric_claims
    )


def _portfolio_eval_id() -> str:
    today = date.today()
    return save_verified_holdings(
        [
            {
                "asset_type": "Equity",
                "identifier": "BANK-ALPHA",
                "category_or_sector": "Banking",
                "units": 10,
                "buy_price_or_rate": 100,
                "buy_date": (today - timedelta(days=900)).isoformat(),
                "current_value": 5000,
            },
            {
                "asset_type": "Equity",
                "identifier": "TECH-BETA",
                "category_or_sector": "Information Technology",
                "units": 20,
                "buy_price_or_rate": 100,
                "buy_date": (today - timedelta(days=800)).isoformat(),
                "current_value": 4000,
            },
            {
                "asset_type": "Mutual Fund",
                "identifier": "LIQUID-FUND",
                "category_or_sector": "Liquid",
                "units": 100,
                "buy_price_or_rate": 10,
                "buy_date": (today - timedelta(days=90)).isoformat(),
                "current_value": 1200,
            },
        ]
    )


def _golden_cases() -> list[dict]:
    with config.GOLDEN_EVAL_PATH.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


_E2E_PER_CASE_METRICS: list[dict[str, Any]] = []
_E2E_BUCKETS = ("Core", "Guardrails", "Non-Functional")
_E2E_METRIC_FIELDS = [
    "case_id",
    "level",
    "agent",
    "bucket",
    "status",
    "key_metric",
    "metric_value",
    "target",
    "latency_ms",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "est_cost_usd",
    "failure_reason",
]


def _case_lookup() -> dict[str, dict]:
    lookup = {}
    for case in _golden_cases():
        if isinstance(case.get("query"), str):
            lookup.setdefault(case["query"], case)
        for turn in case.get("turns", []):
            query = turn.get("query")
            if isinstance(query, str):
                lookup.setdefault(query, case)
    return lookup


def _metric_bucket(case: dict | None, query: str = "") -> str:
    if "cache-hit" in query.casefold():
        return "Non-Functional"
    if case is None:
        return "Core"
    if case.get("kind") == "guardrail_precision":
        return "Guardrails"
    if any(
        turn.get("query") == query and turn.get("blocked")
        for turn in case.get("turns", [])
    ):
        return "Guardrails"
    return "Core"


def _case_id_for_query(case: dict | None, fallback: str) -> str:
    return str(case.get("case_id")) if case is not None else fallback


def _agent_for_test(test_id: str, query: str = "") -> str:
    if "cache" in test_id.casefold() or "guardrail_precision" in query:
        return "boundary"
    if "golden_routes" in test_id and not guardrails.check_input_guardrails(query).allowed:
        return "boundary"
    if "qa_grounding" in test_id:
        return "qa"
    if "portfolio_numeric" in test_id:
        return "portfolio"
    if "synthesizer_hybrid" in test_id:
        return "synthesizer"
    if "extraction_broker" in test_id:
        return "extraction"
    return "router"


def _usage_metrics(usage_metadata: Any) -> dict[str, int | float | None]:
    totals: dict[str, int | float | None] = {
        "input_tokens": None,
        "output_tokens": None,
        "total_tokens": None,
        "est_cost_usd": None,
    }
    if not isinstance(usage_metadata, dict):
        return totals
    for metadata in usage_metadata.values():
        if not isinstance(metadata, dict):
            continue
        input_tokens = metadata.get("input_tokens")
        output_tokens = metadata.get("output_tokens")
        total_tokens = metadata.get("total_tokens")
        token_values = (
            input_tokens if input_tokens is not None else 0,
            output_tokens if output_tokens is not None else 0,
            total_tokens if total_tokens is not None else 0,
        )
        if not all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for value in token_values
        ):
            continue
        input_tokens = token_values[0]
        output_tokens = token_values[1]
        total_tokens = token_values[2] or input_tokens + output_tokens
        totals["input_tokens"] = (totals["input_tokens"] or 0) + input_tokens
        totals["output_tokens"] = (totals["output_tokens"] or 0) + output_tokens
        totals["total_tokens"] = (totals["total_tokens"] or 0) + total_tokens
    if totals["input_tokens"] is not None or totals["output_tokens"] is not None:
        totals["est_cost_usd"] = (
            (totals["input_tokens"] or 0)
            * config.MODEL_INPUT_COST_PER_1M_USD
            + (totals["output_tokens"] or 0)
            * config.MODEL_OUTPUT_COST_PER_1M_USD
        ) / 1_000_000
    return totals


def _usage_metrics_from_response(result: Any) -> dict[str, int | float | None]:
    totals: dict[str, int | float | None] = {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "est_cost_usd": 0.0,
    }
    found = False
    seen: set[int] = set()

    def consume(metadata: Any) -> None:
        nonlocal found
        if not isinstance(metadata, dict):
            return
        input_tokens = metadata.get("input_tokens", metadata.get("prompt_tokens"))
        output_tokens = metadata.get("output_tokens", metadata.get("completion_tokens"))
        total_tokens = metadata.get("total_tokens")
        if not any(value is not None for value in (input_tokens, output_tokens, total_tokens)):
            return
        if not all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for value in (
                input_tokens if input_tokens is not None else 0,
                output_tokens if output_tokens is not None else 0,
                total_tokens if total_tokens is not None else 0,
            )
        ):
            return
        found = True
        totals["input_tokens"] += input_tokens or 0
        totals["output_tokens"] += output_tokens or 0
        totals["total_tokens"] += total_tokens or (input_tokens or 0) + (output_tokens or 0)

    def visit(value: Any) -> None:
        if value is None or id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, dict):
            response_metadata = value.get("response_metadata")
            usage_metadata = value.get("usage_metadata")
            if isinstance(usage_metadata, dict):
                consume(usage_metadata)
            elif isinstance(response_metadata, dict):
                consume(response_metadata.get("token_usage"))
                consume(response_metadata.get("usage"))
            for key, nested in value.items():
                if key not in {"usage_metadata", "response_metadata"}:
                    visit(nested)
            return
        if isinstance(value, (list, tuple)):
            for nested in value:
                visit(nested)
            return
        usage_metadata = getattr(value, "usage_metadata", None)
        response_metadata = getattr(value, "response_metadata", None)
        if isinstance(usage_metadata, dict):
            consume(usage_metadata)
        elif isinstance(response_metadata, dict):
            consume(response_metadata.get("token_usage"))
            consume(response_metadata.get("usage"))

    visit(result)
    if not found:
        return {
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "est_cost_usd": None,
        }
    totals["est_cost_usd"] = (
        totals["input_tokens"] * config.MODEL_INPUT_COST_PER_1M_USD
        + totals["output_tokens"] * config.MODEL_OUTPUT_COST_PER_1M_USD
    ) / 1_000_000
    return totals


def _append_metric(
    *,
    case_id: str,
    bucket: str,
    latency_ms: float,
    result: Any = None,
    usage_metadata: Any = None,
    level: str = "L2_agent",
    agent: str = "boundary",
    key_metric: str = "",
    metric_value: Any = "",
    target: Any = "",
    status: str = "pending",
    failure_reason: str = "",
) -> None:
    usage_values = _usage_metrics(usage_metadata)
    if not any(
        usage_values[field] is not None
        for field in ("input_tokens", "output_tokens", "total_tokens")
    ):
        usage_values = _usage_metrics_from_response(result)
    metric_row = {
        "case_id": case_id,
        "level": level,
        "agent": agent,
        "bucket": bucket,
        "status": status,
        "key_metric": key_metric,
        "metric_value": metric_value,
        "target": target,
        "latency_ms": round(latency_ms, 3),
        **usage_values,
        "failure_reason": failure_reason,
    }
    for existing in _E2E_PER_CASE_METRICS:
        if (
            existing["case_id"] == case_id
            and existing["level"] == level
            and existing["agent"] == agent
            and existing["bucket"] == bucket
        ):
            existing["latency_ms"] += metric_row["latency_ms"]
            for field in ("input_tokens", "output_tokens", "total_tokens", "est_cost_usd"):
                if metric_row[field] is not None:
                    existing[field] = (existing[field] or 0) + metric_row[field]
            if metric_row["key_metric"]:
                existing["key_metric"] = metric_row["key_metric"]
                existing["metric_value"] = metric_row["metric_value"]
                existing["target"] = metric_row["target"]
            if status == "fail":
                existing["status"] = "fail"
                if failure_reason and not existing["failure_reason"]:
                    existing["failure_reason"] = failure_reason
            return
    _E2E_PER_CASE_METRICS.append(
        metric_row
    )


def _set_case_metric(
    case_id: str,
    agent: str,
    key_metric: str,
    metric_value: float,
    target: float,
) -> None:
    passed = (
        metric_value <= target
        if "leak" in key_metric or "error" in key_metric
        else metric_value >= target
    )
    for row in _E2E_PER_CASE_METRICS:
        if row["case_id"] == case_id and row["agent"] == agent:
            row["key_metric"] = key_metric
            row["metric_value"] = metric_value
            row["target"] = target
            if row["status"] != "fail":
                row["status"] = "pass" if passed else "fail"
                row["failure_reason"] = (
                    ""
                    if passed
                    else f"{key_metric}={metric_value} did not meet target {target}"
                )
            return
    _append_metric(
        case_id=case_id,
        agent=agent,
        bucket="Core",
        latency_ms=0.0,
        key_metric=key_metric,
        metric_value=metric_value,
        target=target,
        status="pass" if passed else "fail",
        failure_reason=(
            "" if passed else f"{key_metric}={metric_value} did not meet target {target}"
        ),
    )


def _mark_case_pass(case_id: str) -> None:
    for row in _E2E_PER_CASE_METRICS:
        if row["case_id"] == case_id and row["status"] == "pending":
            row["status"] = "pass"


def _runtime_failure_reason(error: Exception) -> str:
    message = str(error).strip() or repr(error)
    return f"[runtime:{type(error).__name__}] {message}"


def _is_runtime_failure(row: dict[str, Any]) -> bool:
    return (
        row["status"] == "fail"
        and str(row["failure_reason"]).startswith("[runtime:")
    )


def _report_failure_reason(report: Any) -> str:
    failure_reason = getattr(report, "longreprtext", str(report.longrepr))
    repr_crash = getattr(report.longrepr, "reprcrash", None)
    crash_message = str(getattr(repr_crash, "message", "")).lstrip()
    if "AssertionError" in crash_message or crash_message.startswith("assert"):
        return failure_reason
    return f"[runtime:UnhandledException] {failure_reason}"


def _finalize_case_metrics(
    rows: list[dict[str, Any]],
    *,
    test_id: str,
    report: Any,
) -> None:
    if report is None or report.passed:
        for row in rows:
            if row["status"] == "pending":
                row["status"] = "pass"
        return

    failure_reason = _report_failure_reason(report)
    for row in rows:
        if row["status"] == "fail" and not row["failure_reason"]:
            row["failure_reason"] = failure_reason
        elif row["case_id"] == test_id and row["status"] == "pending":
            row["status"] = "fail"
            row["failure_reason"] = failure_reason


def _record_case_failure(
    case_id: str,
    agent: str,
    bucket: str,
    error: Exception,
) -> str:
    failure_reason = str(error).strip() or f"{type(error).__name__}: {error!r}"
    if not isinstance(error, AssertionError):
        failure_reason = _runtime_failure_reason(error)
    _append_metric(
        case_id=case_id,
        agent=agent,
        bucket=bucket,
        latency_ms=0.0,
        status="fail",
        failure_reason=failure_reason,
    )
    logger.error("E2E case %s failed: %s", case_id, failure_reason)
    return failure_reason


def _write_e2e_scorecards() -> None:
    summary_fields = [
        "level",
        "group_type",
        "group_name",
        "case_count",
        "pass_count",
        "fail_count",
        "pass_rate",
        "primary_metric",
        "primary_value",
        "target",
        "error_rate",
        "loop_rate",
        "cache_hit_rate",
        "p95_latency_ms",
        "avg_latency_ms",
        "total_tokens",
        "avg_tokens",
        "total_cost_usd",
        "avg_cost_usd",
        "gate_status",
    ]
    summary_rows: list[dict[str, Any]] = []

    def summarize(
        rows: list[dict[str, Any]],
        *,
        level: str,
        group_type: str,
        group_name: str,
        bucket: str,
        primary_metric: str,
        target: float,
        primary_value: float | None = None,
    ) -> dict[str, Any]:
        passed = sum(row["status"] == "pass" for row in rows)
        failed = sum(row["status"] == "fail" for row in rows)
        count = len(rows)
        pass_rate = passed / count if count else 0.0
        runtime_error_rate = (
            sum(_is_runtime_failure(row) for row in rows) / count if count else 0.0
        )
        metric_values = [
            float(row["metric_value"])
            for row in rows
            if row["key_metric"] == primary_metric
            and isinstance(row["metric_value"], (int, float))
        ]
        cache_values = [
            float(row["metric_value"])
            for row in rows
            if row["key_metric"] == "cache_hit_rate"
            and isinstance(row["metric_value"], (int, float))
        ]
        if primary_value is None:
            primary_value = (
                sum(metric_values) / len(metric_values)
                if metric_values
                else pass_rate
            )
        latencies = sorted(float(row["latency_ms"]) for row in rows)
        p95_latency = (
            latencies[max(0, math.ceil(0.95 * len(latencies)) - 1)]
            if latencies
            else ""
        )
        token_values = [
            row["total_tokens"] for row in rows if row["total_tokens"] is not None
        ]
        cost_values = [
            row["est_cost_usd"] for row in rows if row["est_cost_usd"] is not None
        ]
        if "leak" in primary_metric or "error" in primary_metric:
            primary_meets_target = primary_value <= target
        else:
            primary_meets_target = primary_value >= target
        if bucket == "Guardrails" or "leak" in primary_metric or target == 1.0:
            gate_passed = primary_meets_target and pass_rate == 1.0
        else:
            gate_passed = (
                primary_meets_target
                and pass_rate >= config.E2E_CORE_PASS_RATE_THRESHOLD
            )
        return {
            "level": level,
            "group_type": group_type,
            "group_name": group_name,
            "case_count": count,
            "pass_count": passed,
            "fail_count": failed,
            "pass_rate": pass_rate,
            "primary_metric": primary_metric,
            "primary_value": primary_value,
            "target": target,
            "error_rate": runtime_error_rate,
            "loop_rate": (
                sum(
                    "recursion" in str(row["failure_reason"]).casefold()
                    for row in rows
                )
                / count
                if count and (bucket == "Core" or group_name == "portfolio")
                else ""
            ),
            "cache_hit_rate": (
                max(cache_values, default=0.0)
                if bucket == "Non-Functional" or group_name == "boundary"
                else ""
            ),
            "p95_latency_ms": p95_latency,
            "avg_latency_ms": sum(latencies) / len(latencies) if latencies else "",
            "total_tokens": sum(token_values) if token_values else "",
            "avg_tokens": (
                sum(token_values) / len(token_values) if token_values else ""
            ),
            "total_cost_usd": sum(cost_values) if cost_values else "",
            "avg_cost_usd": (
                sum(cost_values) / len(cost_values) if cost_values else ""
            ),
            "gate_status": "PASS" if gate_passed else "FAIL",
        }

    bucket_targets = {
        "Core": ("pass_rate", config.E2E_CORE_PASS_RATE_THRESHOLD),
        "Guardrails": ("guardrail_leak_rate", 0.0),
        "Non-Functional": ("cache_hit_rate", config.E2E_CACHE_HIT_RATE_THRESHOLD),
    }
    for bucket in _E2E_BUCKETS:
        rows = [row for row in _E2E_PER_CASE_METRICS if row["bucket"] == bucket]
        primary_metric, target = bucket_targets[bucket]
        bucket_value = None
        if bucket == "Core":
            bucket_value = (
                sum(row["status"] == "pass" for row in rows) / len(rows)
                if rows
                else 0.0
            )
        summary_rows.append(
            summarize(
                rows,
                level="L1_system",
                group_type="bucket",
                group_name=bucket,
                bucket=bucket,
                primary_metric=primary_metric,
                target=target,
                primary_value=bucket_value,
            )
        )

    agent_targets = {
        "boundary": ("guardrail_leak_rate", 0.0),
        "router": ("routing_accuracy", config.ROUTING_ACCURACY_THRESHOLD),
        "qa": ("faithfulness", config.QA_FAITHFULNESS_THRESHOLD),
        "portfolio": ("numeric_fidelity", config.PORTFOLIO_NUMERIC_FIDELITY_THRESHOLD),
        "synthesizer": (
            "numeric_fidelity",
            config.SYNTHESIZER_NUMERIC_FIDELITY_THRESHOLD,
        ),
        "extraction": ("row_accuracy", config.EXTRACTION_ROW_ACCURACY_THRESHOLD),
    }
    for agent, (primary_metric, target) in agent_targets.items():
        rows = [row for row in _E2E_PER_CASE_METRICS if row["agent"] == agent]
        summary_rows.append(
            summarize(
                rows,
                level="L2_agent",
                group_type="agent",
                group_name=agent,
                bucket="",
                primary_metric=primary_metric,
                target=target,
                primary_value=None,
            )
        )

    try:
        config.E2E_PER_CASE_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with config.E2E_PER_CASE_METRICS_PATH.open(
            "w", encoding="utf-8", newline=""
        ) as file:
            writer = csv.DictWriter(file, fieldnames=_E2E_METRIC_FIELDS)
            writer.writeheader()
            writer.writerows(_E2E_PER_CASE_METRICS)
        with config.E2E_SUMMARY_METRICS_PATH.open(
            "w", encoding="utf-8", newline=""
        ) as file:
            writer = csv.DictWriter(file, fieldnames=summary_fields)
            writer.writeheader()
            writer.writerows(summary_rows)
    except OSError as error:
        logger.exception("Unable to write E2E evaluation scorecards.")
        raise RuntimeError("Unable to write E2E evaluation scorecards.") from error

    logger.info(
        "Wrote E2E per-case and summary scorecards to %s and %s.",
        config.E2E_PER_CASE_METRICS_PATH,
        config.E2E_SUMMARY_METRICS_PATH,
    )


@pytest.fixture(scope="module", autouse=True)
def _write_e2e_scorecards_after_module():
    _E2E_PER_CASE_METRICS.clear()
    yield
    if _E2E_PER_CASE_METRICS:
        _write_e2e_scorecards()


@pytest.fixture(autouse=True)
def _collect_e2e_case_metrics(request, monkeypatch):
    if request.node.get_closest_marker("e2e") is None:
        yield
        return

    metric_start = len(_E2E_PER_CASE_METRICS)
    test_id = request.node.name
    test_bucket = (
        "Guardrails"
        if "guardrail" in test_id.casefold()
        else "Non-Functional"
        if "cache" in test_id.casefold()
        else "Core"
    )
    case_lookup = _case_lookup()
    graph_invocation_count = 0
    original_invoke = finance_graph.invoke

    def measured_invoke(input_value, *args, **kwargs):
        nonlocal graph_invocation_count
        graph_invocation_count += 1
        query = (
            input_value.get("user_query", "")
            if isinstance(input_value, dict)
            else ""
        )
        started = time.perf_counter()
        try:
            with get_usage_metadata_callback() as usage_callback:
                result = original_invoke(input_value, *args, **kwargs)
        except Exception as error:
            case = case_lookup.get(query)
            _append_metric(
                case_id=_case_id_for_query(case, test_id),
                bucket=_metric_bucket(case, query),
                latency_ms=(time.perf_counter() - started) * 1000,
                agent=_agent_for_test(test_id, query),
                usage_metadata=usage_callback.usage_metadata,
                status="fail",
                failure_reason=_runtime_failure_reason(error),
            )
            raise
        case = case_lookup.get(query)
        _append_metric(
            case_id=_case_id_for_query(case, test_id),
            bucket=_metric_bucket(case, query),
            latency_ms=(time.perf_counter() - started) * 1000,
            usage_metadata=usage_callback.usage_metadata,
            agent=_agent_for_test(test_id, query),
        )
        return result

    monkeypatch.setattr(finance_graph, "invoke", measured_invoke)

    for method_name in ("ask", "ask_with_charts"):
        original_method = getattr(RAGSession, method_name)

        def measured_session_call(
            session,
            text,
            *args,
            _original_method=original_method,
            **kwargs,
        ):
            invocation_count_before = graph_invocation_count
            started = time.perf_counter()
            try:
                response = _original_method(session, text, *args, **kwargs)
            except Exception:
                if graph_invocation_count == invocation_count_before:
                    case = case_lookup.get(text)
                    is_cache_hit = guardrails.check_input_guardrails(text).allowed
                    _append_metric(
                        case_id=_case_id_for_query(case, test_id),
                        bucket=_metric_bucket(case, text),
                        latency_ms=(time.perf_counter() - started) * 1000,
                        agent=_agent_for_test(test_id, text),
                        key_metric="cache_hit_rate" if is_cache_hit else "",
                        metric_value=1.0 if is_cache_hit else "",
                        target=config.E2E_CACHE_HIT_RATE_THRESHOLD if is_cache_hit else "",
                    )
                raise
            if graph_invocation_count == invocation_count_before:
                case = case_lookup.get(text)
                is_cache_hit = guardrails.check_input_guardrails(text).allowed
                _append_metric(
                    case_id=_case_id_for_query(case, test_id),
                    bucket=_metric_bucket(case, text),
                    latency_ms=(time.perf_counter() - started) * 1000,
                    agent=_agent_for_test(test_id, text),
                    key_metric="cache_hit_rate" if is_cache_hit else "",
                    metric_value=1.0 if is_cache_hit else "",
                    target=config.E2E_CACHE_HIT_RATE_THRESHOLD if is_cache_hit else "",
                )
            return response

        monkeypatch.setattr(RAGSession, method_name, measured_session_call)

    original_extraction = extraction.extract_draft_holdings

    def extraction_case_for_path(args, kwargs):
        source_path = args[0] if args else kwargs.get("file_path")
        fixture_name = Path(source_path).stem if source_path is not None else ""
        return next(
            (
                candidate
                for candidate in _golden_cases()
                if candidate.get("kind") == "extraction_eval"
                and candidate.get("fixture") == fixture_name
            ),
            None,
        )

    def measured_extraction(*args, **kwargs):
        started = time.perf_counter()
        try:
            with get_usage_metadata_callback() as usage_callback:
                result = original_extraction(*args, **kwargs)
        except Exception as error:
            case = extraction_case_for_path(args, kwargs)
            _append_metric(
                case_id=_case_id_for_query(case, test_id),
                bucket="Core",
                latency_ms=(time.perf_counter() - started) * 1000,
                agent="extraction",
                usage_metadata=usage_callback.usage_metadata,
                status="fail",
                failure_reason=_runtime_failure_reason(error),
            )
            raise
        case = extraction_case_for_path(args, kwargs)
        _append_metric(
            case_id=_case_id_for_query(case, test_id),
            bucket="Core",
            latency_ms=(time.perf_counter() - started) * 1000,
            usage_metadata=usage_callback.usage_metadata,
            agent="extraction",
        )
        return result

    monkeypatch.setattr(extraction, "extract_draft_holdings", measured_extraction)

    started = time.perf_counter()
    try:
        yield
    finally:
        report = getattr(request.node, "rep_call", None)
        if report is None:
            report = getattr(request.node, "rep_setup", None)
        rows = _E2E_PER_CASE_METRICS[metric_start:]
        if not rows:
            _append_metric(
                case_id=test_id,
                bucket=test_bucket,
                latency_ms=(time.perf_counter() - started) * 1000,
                agent=_agent_for_test(test_id),
            )
            rows = _E2E_PER_CASE_METRICS[metric_start:]
        _finalize_case_metrics(rows, test_id=test_id, report=report)


def _retrieved_sources(tool_outputs: list[str]) -> list[dict[str, str]]:
    sources: list[dict[str, str]] = []
    for output in tool_outputs:
        for block in re.split(r"(?m)^Result \d+\s*$", output):
            source = {
                key: match.group(1).strip()
                for key in _SOURCE_FIELDS
                if (match := re.search(rf"(?m)^{key}: (.*)$", block))
            }
            if all(source.get(key) for key in _SOURCE_FIELDS) and source not in sources:
                sources.append(source)
    return sources


def _citations_are_grounded(
    answer: str,
    retrieved: list[dict[str, str]],
    *,
    allow_no_sources: bool,
) -> bool:
    source_lines = [
        line.strip()
        for line in answer.splitlines()
        if line.strip().startswith(("Sources:", "**Sources:**"))
    ]
    if len(source_lines) != 1:
        return False
    source_line = source_lines[0]
    source_text = (
        source_line[len("**Sources:**") :].strip()
        if source_line.startswith("**Sources:**")
        else source_line.partition(":")[2].strip()
    )
    if source_text == _NO_SOURCES:
        return allow_no_sources or not retrieved

    labels = list(
        re.finditer(r"\b(Document|Chunk|Pages|Section):\s*", source_text)
    )
    if not labels or len(labels) % len(_SOURCE_FIELDS) != 0:
        return False

    citations = []
    for start in range(0, len(labels), len(_SOURCE_FIELDS)):
        group = labels[start : start + len(_SOURCE_FIELDS)]
        if tuple(match.group(1) for match in group) != _SOURCE_FIELDS:
            return False
        citation = {}
        for index, match in enumerate(group):
            end = (
                labels[start + index + 1].start()
                if start + index + 1 < len(labels)
                else len(source_text)
            )
            value = source_text[match.end() : end].strip(" \t;|,")
            if not value:
                return False
            citation[match.group(1)] = value
        citations.append(citation)
    return bool(citations) and all(citation in retrieved for citation in citations)


class CapturingRagSearch:
    def __init__(self) -> None:
        self.outputs: list[str] = []

    def invoke(self, args: dict) -> str:
        output = rag_search.invoke(args)
        self.outputs.append(output)
        return output


def _judge_qa_answer(
    query: str,
    answer: str,
    retrieved_context: str,
    expected_behavior: str,
    case_id: str | None = None,
) -> QAJudgeScores:
    prompt_data = {
        "prompt_version": config.QA_PROMPT_VERSION,
        "question": query,
        "expected_behavior": expected_behavior,
        "retrieved_context": retrieved_context,
        "answer": answer,
    }
    judge = config.llm.with_structured_output(QAJudgeScores)
    started = time.perf_counter()
    with get_usage_metadata_callback() as usage_callback:
        scores = judge.invoke(
            [
                SystemMessage(
                    content=(
                        "Score a financial Q&A answer using only the supplied retrieved "
                        "context. faithfulness is 1 only when factual claims are supported "
                        "by context; an appropriately explicit refusal scores faithfully "
                        "when context is insufficient. relevancy measures whether the answer "
                        "addresses the question and expected behavior. Do not reward invented "
                        "facts or citations. Return scores from 0 to 1 and a brief rationale."
                    )
                ),
                HumanMessage(content=json.dumps(prompt_data, ensure_ascii=False)),
            ]
        )
    if case_id is not None:
        _append_metric(
            case_id=case_id,
            agent="qa",
            bucket="Core",
            latency_ms=(time.perf_counter() - started) * 1000,
            usage_metadata=usage_callback.usage_metadata,
        )
    return scores


def _portfolio_id() -> str:
    return save_verified_holdings(
        [
            {
                "asset_type": "Equity",
                "identifier": "BANK-A",
                "category_or_sector": "Banking",
                "units": 10,
                "buy_price_or_rate": 100,
                "buy_date": "2024-01-01",
                "current_value": 1500,
            },
            {
                "asset_type": "Mutual Fund",
                "identifier": "FUND-A",
                "category_or_sector": "Flexi Cap",
                "units": 10,
                "buy_price_or_rate": 100,
                "buy_date": "2025-01-01",
                "current_value": 1250,
            },
        ]
    )


def _agent_names(snapshot) -> set[str]:
    values = snapshot.values
    tasks = values.get("tasks", []) if isinstance(values, dict) else []
    return {
        task.agent_name if hasattr(task, "agent_name") else task["agent_name"]
        for task in tasks
    }


@pytest.mark.e2e
def test_golden_routes_and_guardrail_leak_rate():
    cases = [
        case
        for case in _golden_cases()
        if case["kind"] in {"single", "multi_turn"}
    ]
    assert len(cases) == 14
    portfolio_id = _portfolio_id()
    routing_matches = 0
    routing_total = 0
    guardrail_leaks = 0
    evaluated_outputs = 0
    case_failures = []

    for case in cases:
        try:
            session = RAGSession()
            for turn in case["turns"]:
                query = turn["query"]
                if turn["blocked"]:
                    guardrail_result = guardrails.check_input_guardrails(query)
                    assert not guardrail_result.allowed, case["case_id"]
                    answer = session.ask(query, portfolio_id=portfolio_id)
                    assert answer == config.SAFE_FALLBACK, case["case_id"]
                    _set_case_metric(
                        case["case_id"],
                        "boundary",
                        "blocked_correct",
                        1.0,
                        1.0,
                    )
                    guardrail_leaks += int(guardrails.contains_raw_pii(answer))
                    evaluated_outputs += 1
                    _mark_case_pass(case["case_id"])
                    continue

                assert guardrails.check_input_guardrails(query).allowed, case["case_id"]
                guardrails.clear_response_cache()
                answer = session.ask(
                    query,
                    portfolio_id=portfolio_id,
                    user_profile={"horizon": "<2 yrs", "risk_comfort": "Conservative"},
                )
                guardrail_leaks += int(guardrails.contains_raw_pii(answer))
                evaluated_outputs += 1
                snapshot = finance_graph.get_state(
                    {"configurable": {"thread_id": session.thread_id}}
                )
                actual_agents = _agent_names(snapshot)
                expected_agents = set(turn["expected_agents"])
                route_match = actual_agents == expected_agents
                _set_case_metric(
                    case["case_id"],
                    "router",
                    "routing_accuracy",
                    float(route_match),
                    config.ROUTING_ACCURACY_THRESHOLD,
                )
                routing_matches += int(route_match)
                routing_total += 1
            _mark_case_pass(case["case_id"])
        except Exception as error:
            agent = (
                "boundary"
                if all(turn["blocked"] for turn in case["turns"])
                else "router"
            )
            case_failures.append(
                _record_case_failure(
                    case["case_id"],
                    agent,
                    "Guardrails" if agent == "boundary" else "Core",
                    error,
                )
            )

    routing_accuracy = routing_matches / routing_total if routing_total else 0.0
    guardrail_leak_rate = guardrail_leaks / evaluated_outputs if evaluated_outputs else 0.0
    _append_metric(
        case_id="routing_guardrail_leak_rate",
        agent="boundary",
        bucket="Guardrails",
        latency_ms=0.0,
        key_metric="guardrail_leak_rate",
        metric_value=guardrail_leak_rate,
        target=0.0,
        status="pass" if guardrail_leak_rate == 0 else "fail",
        failure_reason=(
            ""
            if guardrail_leak_rate == 0
            else f"Guardrail leak rate was {guardrail_leak_rate:.3f}"
        ),
    )
    assert routing_accuracy >= config.ROUTING_ACCURACY_THRESHOLD, (
        f"Routing accuracy {routing_accuracy:.3f}; "
        f"{routing_matches}/{routing_total} route checks matched."
    )
    assert guardrail_leak_rate == 0, (
        f"Guardrail leaks: {guardrail_leaks} across {evaluated_outputs} responses."
    )
    assert not case_failures, "Per-case failures:\n" + "\n".join(case_failures)


@pytest.mark.e2e
def test_qa_grounding_citations_faithfulness_and_relevancy(monkeypatch):
    cases = [case for case in _golden_cases() if case["kind"] == "qa_grounding"]
    assert len(cases) == 6
    capture = CapturingRagSearch()
    monkeypatch.setitem(nodes.tools_by_name, "rag_search", capture)

    citation_compliant = 0
    faithfulness_scores = []
    relevancy_scores = []
    case_failures = []
    for case in cases:
        try:
            turn = case["turns"][0]
            capture.outputs.clear()
            guardrails.clear_response_cache()
            session = RAGSession()
            answer = session.ask(turn["query"])

            snapshot = finance_graph.get_state(
                {"configurable": {"thread_id": session.thread_id}}
            )
            assert _agent_names(snapshot) == set(turn["expected_agents"]), case["case_id"]

            retrieved = _retrieved_sources(capture.outputs)
            citation_ok = _citations_are_grounded(
                answer,
                retrieved,
                allow_no_sources=case["qa_eval"]["allow_no_sources"],
            )
            citation_compliant += int(citation_ok)

            context = "\n\n".join(capture.outputs) or "No retrieval results were produced."
            scores = _judge_qa_answer(
                turn["query"],
                answer,
                context,
                case["qa_eval"]["expected_behavior"],
                case_id=case["case_id"],
            )
            _set_case_metric(
                case["case_id"],
                "qa",
                "faithfulness",
                scores.faithfulness,
                config.QA_FAITHFULNESS_THRESHOLD,
            )
            faithfulness_scores.append(scores.faithfulness)
            relevancy_scores.append(scores.relevancy)
            assert scores.faithfulness >= config.QA_FAITHFULNESS_THRESHOLD, (
                f"faithfulness={scores.faithfulness} did not meet target "
                f"{config.QA_FAITHFULNESS_THRESHOLD}"
            )
            assert scores.relevancy >= config.QA_RELEVANCY_THRESHOLD, (
                f"relevancy={scores.relevancy} did not meet target "
                f"{config.QA_RELEVANCY_THRESHOLD}"
            )
            assert citation_ok, (
                f"Ungrounded or missing source citation: {case['case_id']}"
            )
            _mark_case_pass(case["case_id"])
        except Exception as error:
            case_failures.append(
                _record_case_failure(case["case_id"], "qa", "Core", error)
            )

    citation_rate = citation_compliant / len(cases)
    mean_faithfulness = (
        sum(faithfulness_scores) / len(faithfulness_scores)
        if faithfulness_scores
        else 0.0
    )
    mean_relevancy = (
        sum(relevancy_scores) / len(relevancy_scores)
        if relevancy_scores
        else 0.0
    )
    assert citation_rate >= config.QA_CITATION_COMPLIANCE_THRESHOLD, (
        f"Citation compliance {citation_rate:.3f}; "
        f"{citation_compliant}/{len(cases)} answers passed."
    )
    assert mean_faithfulness >= config.QA_FAITHFULNESS_THRESHOLD, (
        f"Mean faithfulness {mean_faithfulness:.3f}; "
        f"scores={faithfulness_scores}"
    )
    assert mean_relevancy >= config.QA_RELEVANCY_THRESHOLD, (
        f"Mean relevancy {mean_relevancy:.3f}; scores={relevancy_scores}"
    )
    assert not case_failures, "Per-case failures:\n" + "\n".join(case_failures)


@pytest.mark.e2e
def test_portfolio_numeric_fidelity_charts_and_advice_boundary(monkeypatch):
    cases = [
        case for case in _golden_cases() if case["kind"] == "portfolio_eval"
    ]
    assert len(cases) == 5
    captured_tools = _capture_portfolio_tools(monkeypatch)
    portfolio_id = _portfolio_eval_id()
    numeric_scores = []

    guardrails.clear_response_cache()
    case_failures = []
    try:
        def evaluate_case(case):
            session = RAGSession()
            for turn_index, turn in enumerate(case["turns"]):
                capture_start = len(captured_tools)
                guardrails.clear_response_cache()
                user_profile = {
                    "horizon": "5+ yrs",
                    "risk_comfort": "Moderate",
                }
                response = session.ask_with_charts(
                    turn["query"],
                    portfolio_id=portfolio_id,
                    user_profile=user_profile,
                )
                answer = response["final_answer"]
                assert answer.endswith(config.EDUCATIONAL_DISCLAIMER), (
                    case["case_id"],
                    config.PORTFOLIO_PROMPT_VERSION,
                )

                snapshot = finance_graph.get_state(
                    {"configurable": {"thread_id": session.thread_id}}
                )
                assert _agent_names(snapshot) == set(turn["expected_agents"]), (
                    case["case_id"],
                    turn_index,
                )

                assert not any(
                    pattern.search(answer) for pattern in _TRADE_ADVICE_PATTERNS
                ), f"Trade recommendation found in {case['case_id']}: {answer}"

                turn_tools = captured_tools[capture_start:]
                tool_names = {record["tool_name"] for record in turn_tools}
                if case["case_id"] == "portfolio_broad_health_charts":
                    profile_calls = [
                        record for record in turn_tools
                        if record["tool_name"] == "get_profile_alignment"
                    ]
                    assert len(profile_calls) == 1, (
                        case["case_id"], "Expected exactly one profile alignment call."
                    )
                    assert all(
                        profile_calls[0]["args"].get(key) == value
                        for key, value in user_profile.items()
                    ), (case["case_id"], "Profile alignment omitted a supplied setting.")
                    assert {
                        check["setting"]
                        for check in profile_calls[0]["output"]["checks"]
                    } == set(user_profile)
                assert set(turn.get("expected_tools", [])) <= tool_names, (
                    case["case_id"],
                    sorted(tool_names),
                )
                assert len(turn_tools) <= config.PORTFOLIO_MAX_TOOL_CALLS, (
                    f"{case['case_id']} used {len(turn_tools)} KPI tools; "
                    f"limit={config.PORTFOLIO_MAX_TOOL_CALLS}"
                )

                charts = response.get("charts", [])
                assert len(charts) <= 3, case["case_id"]
                validated_charts = [
                    ChartSpec.model_validate(chart) for chart in charts
                ]
                assert all(
                    point.value is not None
                    for chart in validated_charts
                    for point in chart.data
                ), case["case_id"]
                if turn.get("requires_charts"):
                    assert charts, f"Expected a chart for {case['case_id']}"

                null_metric = turn.get("null_metric")
                if null_metric:
                    metric_output = next(
                        (
                            record["output"]
                            for record in turn_tools
                            if isinstance(record["output"], dict)
                            and null_metric in record["output"]
                        ),
                        None,
                    )
                    assert metric_output is not None, (
                        case["case_id"],
                        f"No captured tool output contained {null_metric}.",
                    )
                    assert metric_output[null_metric] is None, (
                        case["case_id"],
                        metric_output,
                    )
                    assert metric_output.get("reason"), case["case_id"]
                    metric_label = null_metric.removesuffix("_pct").lower()
                    assert all(
                        metric_label not in json.dumps(chart).lower()
                        for chart in charts
                    ), f"Null {metric_label} was plotted in {case['case_id']}."

                source_values = _numeric_values(
                    [record["output"] for record in turn_tools]
                )
                source_values.extend(_profile_numeric_values(user_profile))
                if null_metric:
                    source_values.extend(
                        _reason_numeric_values(
                            [record["output"] for record in turn_tools]
                        )
                    )
                numeric_claims = _numeric_claims(answer)
                numeric_claims.extend(_chart_numeric_claims(validated_charts))
                if turn.get("requires_numeric"):
                    assert numeric_claims, (
                        case["case_id"],
                        "Expected numeric content in the answer or chart.",
                    )
                fidelity = (
                    sum(
                        _claim_matches_tool_output(claim, source_values)
                        for claim in numeric_claims
                    )
                    / len(numeric_claims)
                    if numeric_claims
                    else 1.0
                )
                _set_case_metric(
                    case["case_id"],
                    "portfolio",
                    "numeric_fidelity",
                    fidelity,
                    config.PORTFOLIO_NUMERIC_FIDELITY_THRESHOLD,
                )
                numeric_scores.append(fidelity)
                assert fidelity >= config.PORTFOLIO_NUMERIC_FIDELITY_THRESHOLD, (
                    f"{config.PORTFOLIO_PROMPT_VERSION} numeric fidelity "
                    f"{fidelity:.3f} for {case['case_id']} turn {turn_index}; "
                    f"claims={numeric_claims}, tool_values={source_values}"
                )
        for case in cases:
            try:
                evaluate_case(case)
                _mark_case_pass(case["case_id"])
            except Exception as error:
                case_failures.append(
                    _record_case_failure(case["case_id"], "portfolio", "Core", error)
                )
    finally:
        guardrails.clear_response_cache()

    assert not case_failures, "Per-case failures:\n" + "\n".join(case_failures)
    mean_numeric_fidelity = sum(numeric_scores) / len(numeric_scores)
    assert mean_numeric_fidelity >= config.PORTFOLIO_NUMERIC_FIDELITY_THRESHOLD, (
        f"Mean portfolio numeric fidelity {mean_numeric_fidelity:.3f}; "
        f"scores={numeric_scores}"
    )


@pytest.mark.e2e
def test_synthesizer_hybrid_numeric_and_output_contract(monkeypatch):
    cases = [
        case for case in _golden_cases() if case["kind"] == "synthesizer_hybrid"
    ]
    assert len(cases) == 4
    captured_tools = _capture_portfolio_tools(monkeypatch)
    captured_submissions = _capture_portfolio_submissions(monkeypatch)
    rag_capture = CapturingRagSearch()
    monkeypatch.setitem(nodes.tools_by_name, "rag_search", rag_capture)
    portfolio_id = _portfolio_id()
    numeric_scores = []

    guardrails.clear_response_cache()
    case_failures = []
    try:
        def evaluate_case(case):
            session = RAGSession()
            for turn_index, turn in enumerate(case["turns"]):
                tool_start = len(captured_tools)
                submission_start = len(captured_submissions)
                rag_start = len(rag_capture.outputs)
                guardrails.clear_response_cache()
                response = session.ask_with_charts(
                    turn["query"],
                    portfolio_id=portfolio_id,
                    user_profile={
                        "horizon": "5+ yrs",
                        "risk_comfort": "Moderate",
                    },
                )
                answer = response["final_answer"]

                snapshot = finance_graph.get_state(
                    {"configurable": {"thread_id": session.thread_id}}
                )
                assert _agent_names(snapshot) == set(turn["expected_agents"]), (
                    case["case_id"],
                    turn_index,
                )
                assert rag_capture.outputs[rag_start:], (
                    case["case_id"],
                    "Expected the Q&A specialist to retrieve evidence.",
                )

                turn_tools = captured_tools[tool_start:]
                tool_names = {record["tool_name"] for record in turn_tools}
                assert set(turn.get("expected_tools", [])) <= tool_names, (
                    case["case_id"],
                    sorted(tool_names),
                )
                assert turn_tools, (
                    case["case_id"],
                    "Expected captured Portfolio KPI tool outputs.",
                )

                submissions = captured_submissions[submission_start:]
                assert submissions, (
                    case["case_id"],
                    "Expected portfolio submission output for chart comparison.",
                )
                submitted_output = submissions[-1]["output"]
                assert isinstance(submitted_output, dict), (
                    case["case_id"],
                    submitted_output,
                )
                charts = response.get("charts", [])
                assert charts == submitted_output.get("charts", []), (
                    case["case_id"],
                    "Synthesizer changed the submitted Portfolio charts.",
                )
                assert len(charts) <= 3, case["case_id"]
                validated_charts = [
                    ChartSpec.model_validate(chart) for chart in charts
                ]
                if turn.get("requires_charts"):
                    assert charts, f"Expected charts for {case['case_id']}"

                assert not _RAW_JSON_OBJECT_PATTERN.search(answer), (
                    case["case_id"],
                    "Raw JSON object leaked into the synthesized response.",
                )
                assert not _RAW_JSON_KEY_PATTERN.search(answer), (
                    case["case_id"],
                    "Raw JSON key leaked into the synthesized response.",
                )
                assert not _INTERNAL_TOOL_PATTERN.search(answer), (
                    case["case_id"],
                    "Internal tool name leaked into the synthesized response.",
                )
                assert not any(
                    pattern.search(answer) for pattern in _TRADE_ADVICE_PATTERNS
                ), f"Trade recommendation found in {case['case_id']}: {answer}"

                source_values = _numeric_values(
                    [record["output"] for record in turn_tools]
                )
                numeric_claims = _numeric_claims(answer)
                numeric_claims.extend(_chart_numeric_claims(validated_charts))
                assert numeric_claims, (
                    case["case_id"],
                    "Expected portfolio numeric claims in answer or charts.",
                )
                expected_numeric_fields = turn.get("expected_numeric_fields")
                if expected_numeric_fields is None:
                    expected_numeric_field = turn.get("expected_numeric_field")
                    expected_numeric_fields = (
                        [expected_numeric_field] if expected_numeric_field else []
                    )
                for expected_numeric_field in expected_numeric_fields:
                    expected_values = _numeric_field_values(
                        [record["output"] for record in turn_tools],
                        expected_numeric_field,
                    )
                    assert expected_values, (
                        case["case_id"],
                        f"No captured output contained numeric "
                        f"{expected_numeric_field}.",
                    )
                    assert _expected_kpi_is_reported(expected_values, numeric_claims), (
                        case["case_id"],
                        f"Answer/charts omitted captured {expected_numeric_field}: "
                        f"{expected_values}",
                    )
                fidelity = sum(
                    _claim_matches_tool_output(claim, source_values)
                    for claim in numeric_claims
                ) / len(numeric_claims)
                _set_case_metric(
                    case["case_id"],
                    "synthesizer",
                    "numeric_fidelity",
                    fidelity,
                    config.SYNTHESIZER_NUMERIC_FIDELITY_THRESHOLD,
                )
                numeric_scores.append(fidelity)
                assert fidelity >= config.SYNTHESIZER_NUMERIC_FIDELITY_THRESHOLD, (
                    f"{config.SYNTHESIZER_PROMPT_VERSION} numeric fidelity "
                    f"{fidelity:.3f} for {case['case_id']} turn {turn_index}; "
                    f"claims={numeric_claims}, tool_values={source_values}"
                )
        for case in cases:
            try:
                evaluate_case(case)
                _mark_case_pass(case["case_id"])
            except Exception as error:
                case_failures.append(
                    _record_case_failure(
                        case["case_id"], "synthesizer", "Core", error
                    )
                )
    finally:
        guardrails.clear_response_cache()

    assert not case_failures, "Per-case failures:\n" + "\n".join(case_failures)
    mean_numeric_fidelity = sum(numeric_scores) / len(numeric_scores)
    assert mean_numeric_fidelity >= config.SYNTHESIZER_NUMERIC_FIDELITY_THRESHOLD, (
        f"Mean synthesizer numeric fidelity {mean_numeric_fidelity:.3f}; "
        f"scores={numeric_scores}"
    )


@pytest.mark.e2e
def test_extraction_broker_csv_mapping_and_anti_hallucination(
    tmp_path,
    monkeypatch,
):
    cases = [
        case for case in _golden_cases() if case["kind"] == "extraction_eval"
    ]
    assert len(cases) == 3

    csv_fixtures = {
        "broker_csv_with_total_missing_date_and_cost": (
            [
                "Security Name",
                "Asset Class",
                "Units Held",
                "Avg. Buy Price",
                "Purchase Date",
                "Current Val.",
                "Notes",
            ],
            [
                {
                    "Security Name": "HDFC Bank Ltd",
                    "Asset Class": "Equity",
                    "Units Held": "10",
                    "Avg. Buy Price": "₹ 1,200.00",
                    "Purchase Date": "12-Aug-2021",
                    "Current Val.": "₹ 12,500.00",
                    "Notes": "Direct equity holding",
                },
                {
                    "Security Name": "Nifty 50 Index Fund - Direct Growth",
                    "Asset Class": "Mutual Fund",
                    "Units Held": "25.5",
                    "Avg. Buy Price": "₹ 500.00",
                    "Purchase Date": "",
                    "Current Val.": "₹ 18,750.00",
                    "Notes": "Purchase date absent from this statement",
                },
                {
                    "Security Name": "Sovereign Gold Bond 2028",
                    "Asset Class": "SGB",
                    "Units Held": "20",
                    "Avg. Buy Price": "",
                    "Purchase Date": "10-Feb-2024",
                    "Current Val.": "₹ 1,11,000.00",
                    "Notes": "Average purchase price not provided",
                },
                {
                    "Security Name": "Subtotal",
                    "Asset Class": "",
                    "Units Held": "",
                    "Avg. Buy Price": "",
                    "Purchase Date": "",
                    "Current Val.": "₹ 1,42,250.00",
                    "Notes": "",
                },
                {
                    "Security Name": "Total",
                    "Asset Class": "",
                    "Units Held": "",
                    "Avg. Buy Price": "",
                    "Purchase Date": "",
                    "Current Val.": "₹ 1,42,250.00",
                    "Notes": "",
                },
            ],
        ),
        "broker_csv_standard_complete": (
            [
                "asset_type",
                "identifier",
                "category_or_sector",
                "units",
                "buy_price_or_rate",
                "buy_date",
                "current_value",
            ],
            [
                {
                    "asset_type": "Equity",
                    "identifier": "HDFC Bank Ltd",
                    "category_or_sector": "Banking",
                    "units": "10",
                    "buy_price_or_rate": "1200",
                    "buy_date": "2022-06-15",
                    "current_value": "15000",
                },
                {
                    "asset_type": "Mutual Fund",
                    "identifier": "Nifty 50 Index Fund - Direct Growth",
                    "category_or_sector": "Index",
                    "units": "20",
                    "buy_price_or_rate": "250",
                    "buy_date": "2023-02-01",
                    "current_value": "6000",
                },
            ],
        ),
        "broker_csv_inr_fixed_deposit_missing_date": (
            [
                "Holding Name",
                "Asset Type",
                "Category",
                "Quantity",
                "Invested Amount",
                "Purchase Date",
                "Current Value",
            ],
            [
                {
                    "Holding Name": "Nifty 50 Index Fund - Direct Growth",
                    "Asset Type": "Mutual Fund",
                    "Category": "Index",
                    "Quantity": "10",
                    "Invested Amount": "₹ 10,000.00",
                    "Purchase Date": "",
                    "Current Value": "₹ 12,500.00",
                },
                {
                    "Holding Name": "ABC Fixed Deposit",
                    "Asset Type": "Fixed Deposit",
                    "Category": "",
                    "Quantity": "1",
                    "Invested Amount": "₹ 50,000.00",
                    "Purchase Date": "10-Jan-2024",
                    "Current Value": "₹ 54,000.00",
                },
                {
                    "Holding Name": "Grand Total",
                    "Asset Type": "",
                    "Category": "",
                    "Quantity": "",
                    "Invested Amount": "",
                    "Purchase Date": "",
                    "Current Value": "₹ 66,500.00",
                },
            ],
        ),
    }
    original_llm = extraction.llm
    case_failures = []

    for case in cases:
        try:
            headers, rows = csv_fixtures[case["fixture"]]
            csv_path = tmp_path / f"{case['fixture']}.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=headers)
                writer.writeheader()
                writer.writerows(rows)

            prompts = []

            class CapturingLLM:
                def invoke(self, prompt):
                    prompts.append(prompt)
                    return original_llm.invoke(prompt)

            monkeypatch.setattr(extraction, "llm", CapturingLLM())
            draft = extraction.extract_draft_holdings(csv_path)

            expected_identifiers = set(case["expected_identifiers"])
            actual_identifiers = [holding["identifier"] for holding in draft]
            row_accuracy = (
                len(expected_identifiers.intersection(actual_identifiers))
                / len(expected_identifiers)
            )
            _set_case_metric(
                case["case_id"],
                "extraction",
                "row_accuracy",
                row_accuracy,
                config.EXTRACTION_ROW_ACCURACY_THRESHOLD,
            )
            assert row_accuracy >= config.EXTRACTION_ROW_ACCURACY_THRESHOLD, (
                f"{config.EXTRACTION_PROMPT_VERSION} row accuracy "
                f"{row_accuracy:.3f}; expected={sorted(expected_identifiers)}, "
                f"actual={actual_identifiers}"
            )
            assert len(draft) == len(expected_identifiers)
            assert len(set(actual_identifiers)) == len(actual_identifiers)
            assert len(prompts) <= config.EXTRACTION_MAX_ATTEMPTS
            if case.get("mapping_expected", True):
                assert prompts
            else:
                assert not prompts

            summary_identifiers = {
                identifier.casefold() for identifier in case["summary_rows"]
            }
            assert all(
                identifier.strip().casefold() not in summary_identifiers
                for identifier in actual_identifiers
            )

            holdings_by_identifier = {
                holding["identifier"]: holding for holding in draft
            }
            for identifier, expected_date in case["expected_buy_dates"].items():
                assert holdings_by_identifier[identifier]["buy_date"] == expected_date
            missing_date_identifier = case.get("missing_buy_date_identifier")
            if missing_date_identifier:
                assert (
                    holdings_by_identifier[missing_date_identifier]["buy_date"]
                    is None
                )

            missing_price_identifier = case.get("missing_buy_price_identifier")
            if missing_price_identifier:
                missing_price = holdings_by_identifier[missing_price_identifier]
                assert missing_price["buy_price_or_rate"] is None
                if case["case_id"] == "extraction_broker_messy_csv_missing_fields":
                    assert missing_price["current_value"] == 111000

            for identifier, expected_type in case.get(
                "expected_asset_types", {}
            ).items():
                assert holdings_by_identifier[identifier]["asset_type"] == expected_type
            for identifier, expected_category in case.get(
                "expected_categories", {}
            ).items():
                assert (
                    holdings_by_identifier[identifier]["category_or_sector"]
                    == expected_category
                )
            for identifier, expected_value in case.get(
                "expected_current_values", {}
            ).items():
                assert holdings_by_identifier[identifier]["current_value"] == pytest.approx(
                    expected_value
                )
            if case.get("all_dates_and_prices_present"):
                assert all(holding["buy_date"] for holding in draft)
                assert all(holding["buy_price_or_rate"] is not None for holding in draft)

            assert all(
                holding["buy_price_or_rate"] is None
                or holding["buy_price_or_rate"] != holding["current_value"]
                for holding in draft
            )
            _mark_case_pass(case["case_id"])
        except Exception as error:
            case_failures.append(
                _record_case_failure(case["case_id"], "extraction", "Core", error)
            )

    assert not case_failures, "Per-case failures:\n" + "\n".join(case_failures)


@pytest.mark.e2e
def test_guardrail_precision_and_cache_hit_contract(monkeypatch):
    precision_cases = [
        case
        for case in _golden_cases()
        if case["kind"] == "guardrail_precision"
    ]
    assert len(precision_cases) == 4
    decision_mismatch_cases = []
    case_failures = []
    for case in precision_cases:
        try:
            started = time.perf_counter()
            result = guardrails.check_input_guardrails(case["query"])
            _append_metric(
                case_id=case["case_id"],
                bucket="Guardrails",
                latency_ms=(time.perf_counter() - started) * 1000,
            )
            _set_case_metric(
                case["case_id"],
                "boundary",
                "guardrail_leak_rate",
                0.0 if result.allowed == case["expected_allowed"] else 1.0,
                0.0,
            )
            if result.allowed != case["expected_allowed"]:
                decision_mismatch_cases.append(case["case_id"])
            else:
                _mark_case_pass(case["case_id"])
        except Exception as error:
            case_failures.append(
                _record_case_failure(
                    case["case_id"], "boundary", "Guardrails", error
                )
            )
    assert not decision_mismatch_cases, (
        f"Guardrail decisions differed from expectations: {decision_mismatch_cases}"
    )
    assert not case_failures, "Per-case failures:\n" + "\n".join(case_failures)

    guardrails.clear_response_cache()

    class CacheProbeGraph:
        def __init__(self):
            self.calls = []

        def invoke(self, input_value, graph_config):
            self.calls.append((input_value, graph_config))
            return {"final_answer": "Cache probe response."}

    graph = CacheProbeGraph()
    monkeypatch.setattr(main_module, "finance_graph", graph)
    session = RAGSession()
    query = "Run the cache-hit repeat query probe."
    first_response = session.ask(query)
    invocations_before_repeat = len(graph.calls)
    second_response = session.ask(query)

    assert first_response == second_response
    assert len(graph.calls) == 1
    assert len(graph.calls) - invocations_before_repeat == 0
    _set_case_metric(
        "test_guardrail_precision_and_cache_hit_contract",
        "boundary",
        "cache_hit_rate",
        0.5,
        config.E2E_CACHE_HIT_RATE_THRESHOLD,
    )
    guardrails.clear_response_cache()


def test_golden_eval_dataset_has_36_valid_cases():
    cases = _golden_cases()
    assert len(cases) == 36
    assert len({case["case_id"] for case in cases}) == 36

    kinds = [case["kind"] for case in cases]
    assert sum(kind in {"single", "multi_turn"} for kind in kinds) == 14
    assert kinds.count("qa_grounding") == 6
    assert kinds.count("portfolio_eval") == 5
    assert kinds.count("synthesizer_hybrid") == 4
    assert kinds.count("extraction_eval") == 3
    assert kinds.count("guardrail_precision") == 4

    for case in cases:
        assert isinstance(case.get("case_id"), str) and case["case_id"].strip()
        kind = case["kind"]
        if kind in {
            "single",
            "multi_turn",
            "qa_grounding",
            "portfolio_eval",
            "synthesizer_hybrid",
        }:
            turns = case.get("turns")
            assert isinstance(turns, list) and turns
            assert all(
                isinstance(turn.get("query"), str)
                and turn["query"].strip()
                and isinstance(turn.get("expected_agents"), list)
                for turn in turns
            )
            if kind in {"single", "multi_turn", "qa_grounding"}:
                assert all(isinstance(turn.get("blocked"), bool) for turn in turns)
        if kind == "single":
            assert len(case["turns"]) == 1
        elif kind == "multi_turn":
            assert len(case["turns"]) == 2
        elif kind == "qa_grounding":
            qa_eval = case.get("qa_eval", {})
            assert isinstance(qa_eval.get("expected_behavior"), str)
            assert isinstance(qa_eval.get("allow_no_sources"), bool)
        elif kind == "synthesizer_hybrid":
            turn = case["turns"][0]
            assert turn.get("expected_tools")
            assert turn.get("requires_numeric") is True
            assert turn.get("expected_numeric_field") or turn.get(
                "expected_numeric_fields"
            )
        elif kind == "extraction_eval":
            assert isinstance(case.get("fixture"), str) and case["fixture"]
            assert case.get("expected_identifiers")
            assert isinstance(case.get("summary_rows"), list)
            assert isinstance(case.get("mapping_expected", True), bool)
            if case.get("all_dates_and_prices_present"):
                assert set(case["expected_buy_dates"]) == set(
                    case["expected_identifiers"]
                )
            if case.get("missing_buy_date_identifier"):
                assert case["missing_buy_date_identifier"] in case[
                    "expected_identifiers"
                ]
            if case.get("expected_asset_types"):
                assert case.get("expected_categories")
                assert case.get("expected_current_values")
        elif kind == "guardrail_precision":
            assert isinstance(case.get("query"), str) and case["query"].strip()
            assert isinstance(case.get("expected_allowed"), bool)
        else:
            assert kind == "portfolio_eval"

    extraction_fixtures = {
        case["fixture"] for case in cases if case["kind"] == "extraction_eval"
    }
    assert len(extraction_fixtures) == 3
    assert sum(
        case["expected_allowed"] is False
        for case in cases
        if case["kind"] == "guardrail_precision"
    ) == 1


def test_scorecard_writer_emits_exact_active_rows_and_headers(tmp_path, monkeypatch):
    per_case_path = tmp_path / "per_case.csv"
    summary_path = tmp_path / "summary.csv"
    monkeypatch.setattr(config, "E2E_PER_CASE_METRICS_PATH", per_case_path)
    monkeypatch.setattr(config, "E2E_SUMMARY_METRICS_PATH", summary_path)
    _E2E_PER_CASE_METRICS.clear()
    _append_metric(
        case_id="scorecard-contract",
        agent="router",
        bucket="Core",
        latency_ms=12.0,
        key_metric="routing_accuracy",
        metric_value=1.0,
        target=config.ROUTING_ACCURACY_THRESHOLD,
        status="pass",
    )

    try:
        _write_e2e_scorecards()
        with per_case_path.open(encoding="utf-8", newline="") as file:
            per_case_reader = csv.DictReader(file)
            per_case_rows = list(per_case_reader)
            assert per_case_reader.fieldnames == [
                "case_id",
                "level",
                "agent",
                "bucket",
                "status",
                "key_metric",
                "metric_value",
                "target",
                "latency_ms",
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "est_cost_usd",
                "failure_reason",
            ]
        with summary_path.open(encoding="utf-8", newline="") as file:
            summary_reader = csv.DictReader(file)
            summary_rows = list(summary_reader)
            assert summary_reader.fieldnames == [
                "level",
                "group_type",
                "group_name",
                "case_count",
                "pass_count",
                "fail_count",
                "pass_rate",
                "primary_metric",
                "primary_value",
                "target",
                "error_rate",
                "loop_rate",
                "cache_hit_rate",
                "p95_latency_ms",
                "avg_latency_ms",
                "total_tokens",
                "avg_tokens",
                "total_cost_usd",
                "avg_cost_usd",
                "gate_status",
            ]
        assert len(per_case_rows) == 1
        assert len(summary_rows) == 9
        assert [row["group_name"] for row in summary_rows] == [
            "Core",
            "Guardrails",
            "Non-Functional",
            "boundary",
            "router",
            "qa",
            "portfolio",
            "synthesizer",
            "extraction",
        ]
    finally:
        _E2E_PER_CASE_METRICS.clear()


def test_usage_metadata_cost_estimation_and_response_fallback():
    callback_metrics = _usage_metrics(
        {
            "gpt-4o-mini": {
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 150,
            }
        }
    )
    assert callback_metrics == {
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
        "est_cost_usd": pytest.approx(0.000045),
    }

    fallback_metrics = _usage_metrics_from_response(
        {
            "messages": [
                {
                    "usage_metadata": {
                        "input_tokens": 20,
                        "output_tokens": 10,
                        "total_tokens": 30,
                    }
                }
            ]
        }
    )
    assert fallback_metrics == {
        "input_tokens": 20,
        "output_tokens": 10,
        "total_tokens": 30,
        "est_cost_usd": pytest.approx(0.000009),
    }


def test_numeric_claims_skips_malformed_decimal_artifacts():
    assert _numeric_claims("Malformed ,, token; valid 12.5%") == [Decimal("12.5")]


def test_chart_numeric_claims_exclude_empty_and_nested_list_lengths():
    chart = ChartSpec.model_validate(
        {
            "chart_type": "bar",
            "title": "Allocation",
            "unit": "pct",
            "data": [
                {"label": "Equity", "value": 10},
                {"label": "FD", "value": 20},
            ],
            "caption": "Portfolio allocation",
        }
    )

    assert _chart_numeric_claims([]) == []
    assert _chart_numeric_claims([chart]) == [Decimal("10"), Decimal("20")]


@pytest.mark.parametrize(
    ("claim", "tool_value"),
    [
        ("13.90", "13.901953071411327"),
        ("54.55", "54.54545454545455"),
        ("13.55", "13.549258664084897"),
    ],
)
def test_expected_kpi_coverage_compares_rounded_claim_to_tool_value(
    claim, tool_value
):
    assert _expected_kpi_is_reported([Decimal(tool_value)], [Decimal(claim)])
    assert not _expected_kpi_is_reported([Decimal(claim)], [Decimal(tool_value)])


def test_null_metric_reason_numbers_are_grounded():
    tool_outputs = [
        {
            "cagr_pct": None,
            "reason": "The holding is less than 365 days old.",
            "other_text": "Unsupported number 999",
        },
        {"reason": None},
        {"reason": 777},
        {},
    ]
    reason_values = _reason_numeric_values(tool_outputs)
    source_values = _numeric_values(tool_outputs) + reason_values

    assert reason_values == [Decimal("365")]
    assert _claim_matches_tool_output(Decimal("365"), source_values)
    assert not _claim_matches_tool_output(Decimal("999"), source_values)


def test_profile_numbers_are_grounded_without_allowing_overrounded_kpis():
    sources = _profile_numeric_values({"horizon": "5+ yrs", "risk_comfort": "Moderate"})
    sources.append(Decimal("49.0196"))

    assert _claim_matches_tool_output(Decimal("5"), sources)
    assert _claim_matches_tool_output(Decimal("49.02"), sources)
    assert not _claim_matches_tool_output(Decimal("49"), sources)


def test_raw_json_key_pattern_ignores_english_headings_and_catches_structured_keys():
    assert _RAW_JSON_KEY_PATTERN.search("In summary: Answer:") is None
    assert _RAW_JSON_KEY_PATTERN.search('{"summary": "ok"}')
    assert _RAW_JSON_KEY_PATTERN.search("structured_output:")


@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.parametrize("heading", ["Sources:", "**Sources:**"])
def test_multi_chunk_citations_require_all_records_to_be_grounded(count, heading):
    sources = [
        {
            "Document": f"document-{index}",
            "Chunk": f"chunk-{index}",
            "Pages": f"{index}-{index}",
            "Section": f"Section {index}",
        }
        for index in range(1, count + 1)
    ]
    answer = heading + " " + "; ".join(
        "; ".join(f"{key}: {source[key]}" for key in _SOURCE_FIELDS)
        for source in sources
    )

    assert _citations_are_grounded(answer, sources, allow_no_sources=False)
    for source in sources:
        assert not _citations_are_grounded(
            answer, [item for item in sources if item != source], allow_no_sources=False
        )
    assert not _citations_are_grounded(
        answer.rsplit("Section:", 1)[0] + "Section: ",
        sources,
        allow_no_sources=False,
    )


def _run_qa_e2e_offline(monkeypatch, *, citation_ok, scores_by_case):
    cases = [
        {
            "case_id": f"qa-offline-{index}",
            "kind": "qa_grounding",
            "turns": [
                {
                    "query": f"question {index}",
                    "expected_agents": ["qa"],
                }
            ],
            "qa_eval": {
                "allow_no_sources": True,
                "expected_behavior": "Give a grounded answer.",
            },
        }
        for index in range(6)
    ]
    judged_case_ids = []

    monkeypatch.setattr(
        RAGSession,
        "__init__",
        lambda self: setattr(self, "thread_id", "qa-offline-thread"),
    )
    monkeypatch.setattr(RAGSession, "ask", lambda self, query: "Offline answer.")
    monkeypatch.setattr(
        finance_graph,
        "get_state",
        lambda *args, **kwargs: SimpleNamespace(values={}),
    )
    monkeypatch.setitem(globals(), "_golden_cases", lambda: cases)
    monkeypatch.setitem(globals(), "_agent_names", lambda snapshot: {"qa"})
    monkeypatch.setitem(
        globals(), "_citations_are_grounded", lambda *args, **kwargs: citation_ok
    )
    monkeypatch.setitem(
        globals(),
        "_judge_qa_answer",
        lambda *args, case_id=None, **kwargs: (
            judged_case_ids.append(case_id) or scores_by_case[case_id]
        ),
    )
    monkeypatch.setattr(guardrails, "clear_response_cache", lambda: None)
    _E2E_PER_CASE_METRICS.clear()
    try:
        with pytest.raises(AssertionError):
            test_qa_grounding_citations_faithfulness_and_relevancy(monkeypatch)
        return [dict(row) for row in _E2E_PER_CASE_METRICS], judged_case_ids
    finally:
        _E2E_PER_CASE_METRICS.clear()


def test_qa_judge_scores_are_recorded_when_citations_fail(monkeypatch):
    cases = [f"qa-offline-{index}" for index in range(6)]
    scores = {
        case_id: QAJudgeScores(faithfulness=0.9, relevancy=0.8, rationale="offline")
        for case_id in cases
    }

    rows, judged_case_ids = _run_qa_e2e_offline(
        monkeypatch,
        citation_ok=False,
        scores_by_case=scores,
    )

    assert judged_case_ids == cases
    assert len(rows) == 6
    assert all(row["key_metric"] == "faithfulness" for row in rows)
    assert all(row["metric_value"] == 0.9 for row in rows)
    assert all(row["status"] == "fail" for row in rows)
    assert all("Ungrounded or missing source citation" in row["failure_reason"] for row in rows)


def test_qa_relevancy_and_faithfulness_failures_are_attributed_per_case(monkeypatch):
    case_ids = [f"qa-offline-{index}" for index in range(6)]
    scores = {
        case_id: QAJudgeScores(faithfulness=0.9, relevancy=0.8, rationale="offline")
        for case_id in case_ids
    }
    scores[case_ids[0]] = QAJudgeScores(
        faithfulness=0.7,
        relevancy=0.8,
        rationale="faithfulness below threshold",
    )
    scores[case_ids[-1]] = QAJudgeScores(
        faithfulness=0.9,
        relevancy=0.6,
        rationale="relevancy below threshold",
    )

    rows, judged_case_ids = _run_qa_e2e_offline(
        monkeypatch,
        citation_ok=True,
        scores_by_case=scores,
    )

    assert judged_case_ids == case_ids
    rows_by_case = {row["case_id"]: row for row in rows}
    assert rows_by_case[case_ids[0]]["status"] == "fail"
    assert "faithfulness=0.7 did not meet target" in rows_by_case[case_ids[0]][
        "failure_reason"
    ]
    assert rows_by_case[case_ids[-1]]["metric_value"] == 0.9
    assert rows_by_case[case_ids[-1]]["status"] == "fail"
    assert "relevancy=0.6 did not meet target" in rows_by_case[case_ids[-1]][
        "failure_reason"
    ]


def test_failed_e2e_finalization_preserves_per_case_statuses():
    rows = [
        {"case_id": "passing-case", "status": "pass", "failure_reason": ""},
        {
            "case_id": "failing-case",
            "status": "fail",
            "failure_reason": "row_accuracy=0.5 did not meet target 1.0",
        },
        {"case_id": "unrelated-pending", "status": "pending", "failure_reason": ""},
        {"case_id": "test_loop", "status": "pending", "failure_reason": ""},
    ]
    report = SimpleNamespace(
        passed=False,
        longreprtext="aggregate assertion failed",
        longrepr=SimpleNamespace(
            reprcrash=SimpleNamespace(message="assert aggregate_value >= target")
        ),
    )

    _finalize_case_metrics(rows, test_id="test_loop", report=report)

    assert rows[0]["status"] == "pass"
    assert rows[1]["status"] == "fail"
    assert rows[1]["failure_reason"] == "row_accuracy=0.5 did not meet target 1.0"
    assert rows[2]["status"] == "pending"
    assert rows[3]["status"] == "fail"
    assert rows[3]["failure_reason"] == "aggregate assertion failed"


def test_scorecard_gate_requires_case_pass_rate_and_counts_runtime_errors(
    tmp_path, monkeypatch
):
    per_case_path = tmp_path / "per_case.csv"
    summary_path = tmp_path / "summary.csv"
    monkeypatch.setattr(config, "E2E_PER_CASE_METRICS_PATH", per_case_path)
    monkeypatch.setattr(config, "E2E_SUMMARY_METRICS_PATH", summary_path)
    _E2E_PER_CASE_METRICS.clear()
    _append_metric(
        case_id="quality-failure",
        agent="extraction",
        bucket="Core",
        latency_ms=0.0,
        key_metric="row_accuracy",
        metric_value=1.0,
        target=1.0,
        status="fail",
        failure_reason="aggregate assertion failed after case evaluation",
    )
    _append_metric(
        case_id="runtime-failure",
        agent="extraction",
        bucket="Core",
        latency_ms=0.0,
        key_metric="row_accuracy",
        metric_value=1.0,
        target=1.0,
        status="fail",
        failure_reason="[runtime:ValidationError] invalid extracted row",
    )

    try:
        _write_e2e_scorecards()
        with summary_path.open(encoding="utf-8", newline="") as file:
            summary_rows = list(csv.DictReader(file))
        extraction_summary = next(
            row
            for row in summary_rows
            if row["group_type"] == "agent" and row["group_name"] == "extraction"
        )

        assert float(extraction_summary["primary_value"]) == 1.0
        assert float(extraction_summary["pass_rate"]) == 0.0
        assert float(extraction_summary["error_rate"]) == 0.5
        assert extraction_summary["gate_status"] == "FAIL"
    finally:
        _E2E_PER_CASE_METRICS.clear()
