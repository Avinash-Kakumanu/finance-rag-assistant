import json
import logging
import math
from typing import Literal

from langchain_core.tools import tool

from src import config
from src.agents.portfolio_extraction import get_holdings
from src.schemas import GoalPlanInput

logger = logging.getLogger(__name__)


def _future_value(
    initial: float, monthly: float, years: int, annual_return_pct: float,
    step_up_pct: float = 0.0,
) -> float:
    rate = (1 + annual_return_pct / 100) ** (1 / 12)
    balance = initial
    for year in range(years):
        payment = monthly * (1 + step_up_pct / 100) ** year
        for _ in range(12):
            balance = balance * rate + payment
    if not math.isfinite(balance):
        raise ValueError("The goal inputs produce a value too large to calculate.")
    return balance


def _required_monthly(
    target: float, initial: float, years: int, annual_return_pct: float,
    step_up_pct: float = 0.0,
) -> float:
    initial_future = _future_value(initial, 0, years, annual_return_pct)
    unit_future = _future_value(0, 1, years, annual_return_pct, step_up_pct)
    return max(0.0, (target - initial_future) / unit_future)


def _round(value: float) -> float:
    return round(value, 2)


@tool(args_schema=GoalPlanInput)
def calculate_goal_plan(
    start_mode: Literal["starter_first", "goal_first"] | None = None,
    saving_mode: Literal["lump_sum", "fixed_monthly", "step_up_monthly", "combined"] | None = None,
    goal_label: str | None = None,
    goal_type: Literal["general", "education"] | None = None,
    years: int | None = None,
    monthly_amount: float | None = None,
    lump_sum_amount: float | None = None,
    target_amount_today: float | None = None,
    existing_savings: float | None = None,
    include_portfolio_value: bool = False,
    portfolio_id: str | None = None,
    risk_comfort: Literal["Conservative", "Moderate", "Aggressive"] | None = None,
    expected_return_pct: float | None = None,
    inflation_pct: float | None = None,
    step_up_pct: float | None = None,
    monthly_budget: float | None = None,
) -> str:
    """Calculate an educational goal projection from the provided goal and saving details."""
    plan = GoalPlanInput.model_validate(locals())
    mode = plan.start_mode
    if mode is None:
        if plan.target_amount_today is not None:
            mode = "goal_first"
        elif plan.monthly_amount is not None or plan.lump_sum_amount is not None:
            mode = "starter_first"

    saving = plan.saving_mode
    if saving is None:
        if plan.monthly_amount is not None and plan.lump_sum_amount is not None:
            saving = "combined"
        elif plan.lump_sum_amount is not None:
            saving = "lump_sum"
        elif plan.monthly_amount is not None or mode == "goal_first":
            saving = "fixed_monthly"

    missing = []
    if mode is None:
        missing.append("amount_or_target")
    if plan.years is None:
        missing.append("years")
    if plan.risk_comfort is None and plan.expected_return_pct is None:
        missing.append("risk_comfort_or_expected_return_pct")
    if mode == "goal_first" and plan.target_amount_today is None:
        missing.append("target_amount_today")
    if mode == "starter_first":
        if saving is None:
            missing.append("saving_mode")
        elif saving in {"fixed_monthly", "step_up_monthly", "combined"} and plan.monthly_amount is None:
            missing.append("monthly_amount")
        if saving == "lump_sum" and plan.lump_sum_amount is None:
            missing.append("lump_sum_amount")
        if saving == "combined" and plan.existing_savings is None and plan.lump_sum_amount is None and not plan.include_portfolio_value:
            missing.append("existing_savings_or_lump_sum")
    if saving == "step_up_monthly" and plan.step_up_pct is None:
        missing.append("step_up_pct")
    if plan.include_portfolio_value and not plan.portfolio_id:
        missing.append("portfolio_id")
    if missing:
        return json.dumps({"status": "needs_input", "missing_fields": missing})

    assert mode is not None and saving is not None and plan.years is not None
    years = plan.years
    annual_return = (
        plan.expected_return_pct
        if plan.expected_return_pct is not None
        else config.GOAL_RETURN_BANDS[plan.risk_comfort]
    )
    inflation = (
        plan.inflation_pct
        if plan.inflation_pct is not None
        else config.GOAL_EDUCATION_INFLATION_PCT
        if plan.goal_type == "education"
        else config.GOAL_DEFAULT_INFLATION_PCT
    )
    portfolio_value = (
        sum(float(holding["current_value"]) for holding in get_holdings(plan.portfolio_id))
        if plan.include_portfolio_value else 0.0
    )
    initial = (plan.existing_savings or 0.0) + portfolio_value + (plan.lump_sum_amount or 0.0)
    inflation_factor = (1 + inflation / 100) ** years
    target = plan.target_amount_today * inflation_factor if plan.target_amount_today is not None else None
    fixed_required = (
        _required_monthly(target, initial, years, annual_return)
        if target is not None else None
    )
    step_required = (
        _required_monthly(target, initial, years, annual_return, plan.step_up_pct)
        if target is not None and plan.step_up_pct is not None else None
    )
    lump_required = (
        max(0.0, target / (1 + annual_return / 100) ** years - initial)
        if target is not None else None
    )
    monthly = (
        plan.monthly_amount if plan.monthly_amount is not None
        else plan.monthly_budget if plan.monthly_budget is not None
        else step_required if saving == "step_up_monthly" and step_required is not None
        else fixed_required if fixed_required is not None and saving != "lump_sum"
        else 0.0
    )
    fixed_future = _future_value(initial, monthly, years, annual_return)
    step_future = (
        _future_value(initial, monthly, years, annual_return, plan.step_up_pct)
        if plan.step_up_pct is not None else None
    )
    projected = step_future if saving == "step_up_monthly" else fixed_future
    assert projected is not None
    shortfall = max(0.0, target - projected) if target is not None else None
    levers = None
    if shortfall is not None and shortfall > 0:
        extra_years = None
        for extra in range(1, config.GOAL_MAX_LEVER_YEARS + 1):
            future_target = plan.target_amount_today * (1 + inflation / 100) ** (years + extra)
            if _future_value(initial, monthly, years + extra, annual_return) >= future_target:
                extra_years = extra
                break
        step_needed = None
        if monthly > 0 and years > 1:
            low, high = 0.0, 1.0
            while _future_value(initial, monthly, years, annual_return, high) < target:
                high *= 2
            for _ in range(60):
                middle = (low + high) / 2
                if _future_value(initial, monthly, years, annual_return, middle) >= target:
                    high = middle
                else:
                    low = middle
            step_needed = _round(high)
        levers = {"extra_years": extra_years, "step_up_pct": step_needed}

    flag = years <= config.GOAL_SHORT_HORIZON_YEARS and (
        risk_comfort == "Aggressive" or annual_return > config.GOAL_RETURN_BANDS["Conservative"]
    )
    chart = {
        "chart_type": "bar",
        "title": "Goal projection",
        "unit": "inr",
        "data": [
            {"label": "Future amount", "value": _round(projected)},
            {"label": "Value in today's prices", "value": _round(projected / inflation_factor)},
        ],
        "caption": "Future amounts are estimates; rising prices reduce buying power.",
    }
    if target is not None and abs(_round(projected) - _round(target)) >= 1:
        chart["data"].append({"label": "Future goal cost", "value": _round(target)})
    charts = [chart]
    if step_future is not None:
        charts.append({
            "chart_type": "bar",
            "title": "Fixed and yearly step-up",
            "unit": "inr",
            "data": [
                {"label": "Fixed monthly", "value": _round(fixed_future)},
                {"label": "Yearly step-up", "value": _round(step_future)},
            ],
            "caption": "A step-up means increasing the monthly amount each year.",
        })
    result = {
        "status": "ok",
        "input": plan.model_dump(exclude_none=True),
        "start_mode": mode,
        "saving_mode": saving,
        "years": years,
        "expected_return_pct": annual_return,
        "inflation_pct": inflation,
        "portfolio_value_included": _round(portfolio_value),
        "initial_savings_included": _round(initial),
        "future_target": _round(target) if target is not None else None,
        "fixed_monthly_required": _round(fixed_required) if fixed_required is not None else None,
        "step_up_monthly_required": _round(step_required) if step_required is not None else None,
        "lump_sum_required": _round(lump_required) if lump_required is not None else None,
        "monthly_amount": _round(monthly),
        "fixed_future_value": _round(fixed_future),
        "step_up_future_value": _round(step_future) if step_future is not None else None,
        "future_value": _round(projected),
        "real_worth_today": _round(projected / inflation_factor),
        "shortfall": _round(shortfall) if shortfall is not None else None,
        "shortfall_levers": levers,
        "timeline_risk_flagged": flag,
        "timeline_risk_note": (
            "A short deadline leaves less time to recover from investment losses."
            if flag else "Return estimates are uncertain and are not guarantees."
        ),
        "bucket_notes": {
            "Stocks": "Prices can move sharply, especially over short periods.",
            "Mutual Funds": "Risk depends on what the fund holds; returns can vary.",
            "FDs": "Fixed deposits generally offer more predictable stated interest.",
            "Govt Securities": "Government securities can still change in price before maturity.",
        },
        "charts": charts,
        "active_goal": {
            "goal_label": plan.goal_label,
            "target_amount_today": plan.target_amount_today,
            "years": years,
            "monthly_amount": _round(monthly) if saving != "lump_sum" else None,
        },
    }
    return json.dumps(result, ensure_ascii=False, allow_nan=False)
