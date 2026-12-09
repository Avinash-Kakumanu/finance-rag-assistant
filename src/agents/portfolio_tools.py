import json
import logging
import math
from collections import defaultdict
from datetime import date
from typing import Any, Literal, Optional

from langchain_core.tools import tool

from src import config
from src.agents.portfolio_extraction import get_holdings
from src.schemas import (
    AlignmentInput,
    BaseSliceInput,
    GroupableSliceInput,
    HoldingConcentrationInput,
    SectorConcentrationInput,
)

logger = logging.getLogger(__name__)


class _BasePortfolioInput(BaseSliceInput):
    portfolio_id: str


class _GroupablePortfolioInput(GroupableSliceInput):
    portfolio_id: str


class _HoldingConcentrationToolInput(HoldingConcentrationInput):
    portfolio_id: str
    concentration_threshold_pct: float = config.SINGLE_HOLDING_THRESHOLD_PCT


class _SectorConcentrationToolInput(SectorConcentrationInput):
    portfolio_id: str
    concentration_threshold_pct: float = config.SECTOR_THRESHOLD_PCT


class _AlignmentToolInput(AlignmentInput):
    portfolio_id: str


def _json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _load(portfolio_id: str) -> list[dict[str, Any]]:
    return get_holdings(portfolio_id)


def _invested(holding: dict[str, Any]) -> float:
    units = float(holding["units"])
    price_or_rate = float(holding["buy_price_or_rate"])
    if holding["asset_type"] in {"FD", "Govt Security"} and price_or_rate < 25:
        return units
    return units * price_or_rate


def _asset_class(holding: dict[str, Any]) -> str:
    asset_type = holding["asset_type"]
    if asset_type in {"FD", "Govt Security"}:
        return "Debt"
    if asset_type == "Equity":
        return "Equity"

    category = str(holding["category_or_sector"]).casefold()
    if any(
        term in category
        for term in ("debt", "bond", "fixed income", "liquid", "overnight", "gilt", "money market")
    ):
        return "Debt / Liquid"
    if any(term in category for term in ("hybrid", "balanced", "multi asset")):
        return "Hybrid"
    return "Equity"


def _filter_holdings(
    holdings: list[dict[str, Any]],
    asset_type_filters: Optional[list[str]],
    identifier_filters: Optional[list[str]],
    sector_filters: Optional[list[str]],
) -> list[dict[str, Any]]:
    return [
        holding
        for holding in holdings
        if (asset_type_filters is None or holding["asset_type"] in asset_type_filters)
        and (identifier_filters is None or holding["identifier"] in identifier_filters)
        and (
            sector_filters is None
            or holding["category_or_sector"] in sector_filters
        )
    ]


def _empty_result(holdings: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "status": "empty",
        "available_identifiers": sorted({row["identifier"] for row in holdings}),
        "available_sectors": sorted({row["category_or_sector"] for row in holdings}),
    }


def _slice_result(
    portfolio_id: str,
    asset_type_filters: Optional[list[str]],
    identifier_filters: Optional[list[str]],
    sector_filters: Optional[list[str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
    holdings = _load(portfolio_id)
    selected = _filter_holdings(
        holdings,
        asset_type_filters,
        identifier_filters,
        sector_filters,
    )
    if not selected:
        return holdings, selected, _empty_result(holdings)
    return holdings, selected, None


def _group_values(
    holdings: list[dict[str, Any]],
    group_by: Optional[str],
    value_for: Any,
) -> list[dict[str, Any]]:
    if group_by is None:
        return []
    totals: dict[str, float] = defaultdict(float)
    for holding in holdings:
        totals[str(holding[group_by])] += value_for(holding)
    return [
        {"group": key, "value": totals[key]}
        for key in sorted(totals)
    ]


def _today() -> date:
    return date.today()


def _buy_date(holding: dict[str, Any]) -> date | None:
    value = holding.get("buy_date")
    if value is None or value == "":
        return None
    return value if isinstance(value, date) else date.fromisoformat(str(value))


def _current_total(holdings: list[dict[str, Any]]) -> float:
    return sum(float(holding["current_value"]) for holding in holdings)


def _current_equity_pct(holdings: list[dict[str, Any]]) -> float | None:
    total_value = _current_total(holdings)
    if total_value <= 0:
        return None
    equity_value = sum(
        float(holding["current_value"])
        for holding in holdings
        if _asset_class(holding) == "Equity"
    )
    return equity_value / total_value * 100


@tool(args_schema=_GroupablePortfolioInput)
def get_total_invested(
    portfolio_id: str,
    asset_type_filters: Optional[
        list[Literal["Equity", "Mutual Fund", "FD", "Govt Security"]]
    ] = None,
    identifier_filters: Optional[list[str]] = None,
    sector_filters: Optional[list[str]] = None,
    group_by: Optional[
        Literal["asset_type", "category_or_sector", "identifier"]
    ] = None,
) -> str:
    """Calculate invested amount for a filtered slice, optionally grouped."""
    _, selected, empty = _slice_result(
        portfolio_id, asset_type_filters, identifier_filters, sector_filters
    )
    if empty is not None:
        return _json(empty)
    total = sum(_invested(holding) for holding in selected)
    return _json(
        {
            "status": "ok",
            "denominator": "filtered_slice",
            "total_invested": total,
            "group_by": group_by,
            "groups": _group_values(selected, group_by, _invested),
        }
    )


@tool(args_schema=_GroupablePortfolioInput)
def get_current_value(
    portfolio_id: str,
    asset_type_filters: Optional[
        list[Literal["Equity", "Mutual Fund", "FD", "Govt Security"]]
    ] = None,
    identifier_filters: Optional[list[str]] = None,
    sector_filters: Optional[list[str]] = None,
    group_by: Optional[
        Literal["asset_type", "category_or_sector", "identifier"]
    ] = None,
) -> str:
    """Calculate current value for a filtered slice, optionally grouped."""
    _, selected, empty = _slice_result(
        portfolio_id, asset_type_filters, identifier_filters, sector_filters
    )
    if empty is not None:
        return _json(empty)
    value_for = lambda holding: float(holding["current_value"])
    return _json(
        {
            "status": "ok",
            "denominator": "filtered_slice",
            "current_value": sum(value_for(holding) for holding in selected),
            "group_by": group_by,
            "groups": _group_values(selected, group_by, value_for),
        }
    )


@tool
def get_asset_allocation(portfolio_id: str) -> str:
    """Summarize full-portfolio current value by derived asset class."""
    holdings = _load(portfolio_id)
    total_value = _current_total(holdings)
    if not holdings or total_value <= 0:
        return _json(_empty_result(holdings))
    values: dict[str, float] = defaultdict(float)
    for holding in holdings:
        values[_asset_class(holding)] += float(holding["current_value"])
    return _json(
        {
            "status": "ok",
            "denominator": "full_portfolio",
            "total_current_value": total_value,
            "allocation": [
                {
                    "asset_class": asset_class,
                    "current_value": values[asset_class],
                    "weight_pct": values[asset_class] / total_value * 100,
                }
                for asset_class in ("Equity", "Debt", "Debt / Liquid", "Hybrid")
                if values[asset_class]
            ],
        }
    )


@tool(args_schema=_HoldingConcentrationToolInput)
def get_single_holding_weight(
    portfolio_id: str,
    concentration_threshold_pct: float = config.SINGLE_HOLDING_THRESHOLD_PCT,
) -> str:
    """Report each holding's full-portfolio weight and concentration flag."""
    holdings = _load(portfolio_id)
    total_value = _current_total(holdings)
    if not holdings or total_value <= 0:
        return _json(_empty_result(holdings))
    holdings_by_weight = sorted(
        holdings,
        key=lambda item: (-float(item["current_value"]), item["identifier"]),
    )
    return _json(
        {
            "status": "ok",
            "denominator": "full_portfolio",
            "threshold_pct": concentration_threshold_pct,
            "holdings": [
                {
                    "identifier": holding["identifier"],
                    "current_value": float(holding["current_value"]),
                    "weight_pct": float(holding["current_value"]) / total_value * 100,
                    "flagged": (
                        float(holding["current_value"]) / total_value * 100
                        > concentration_threshold_pct
                    ),
                }
                for holding in holdings_by_weight
            ],
        }
    )


@tool(args_schema=_SectorConcentrationToolInput)
def get_sector_concentration(
    portfolio_id: str,
    concentration_threshold_pct: float = config.SECTOR_THRESHOLD_PCT,
) -> str:
    """Report direct-equity sector weights against full portfolio value."""
    holdings = _load(portfolio_id)
    total_value = _current_total(holdings)
    if not holdings or total_value <= 0:
        return _json(_empty_result(holdings))
    sectors: dict[str, float] = defaultdict(float)
    unclassified_value = 0.0
    for holding in holdings:
        if holding["asset_type"] == "Equity":
            if holding["category_or_sector"].strip().casefold() == "unclassified":
                unclassified_value += float(holding["current_value"])
            else:
                sectors[holding["category_or_sector"]] += float(holding["current_value"])
    return _json(
        {
            "status": "ok" if sectors or unclassified_value else "empty",
            "denominator": "full_portfolio",
            "threshold_pct": concentration_threshold_pct,
            "unclassified_weight_pct": unclassified_value / total_value * 100,
            "available_identifiers": sorted({row["identifier"] for row in holdings}),
            "available_sectors": sorted(
                {row["category_or_sector"] for row in holdings}
            ),
            "sectors": [
                {
                    "sector": sector,
                    "current_value": sectors[sector],
                    "weight_pct": sectors[sector] / total_value * 100,
                    "flagged": sectors[sector] / total_value * 100
                    > concentration_threshold_pct,
                }
                for sector in sorted(sectors)
            ],
        }
    )


@tool
def get_mf_category_overlap(portfolio_id: str) -> str:
    """Find mutual-fund categories containing at least two holdings."""
    holdings = _load(portfolio_id)
    funds_by_category: dict[str, list[str]] = defaultdict(list)
    unclassified_funds = []
    for holding in holdings:
        if holding["asset_type"] == "Mutual Fund":
            if holding["category_or_sector"].strip().casefold() == "unclassified":
                unclassified_funds.append(holding["identifier"])
            else:
                funds_by_category[holding["category_or_sector"]].append(
                    holding["identifier"]
                )
    return _json(
        {
            "status": "ok" if funds_by_category or unclassified_funds else "empty",
            "unclassified_funds": sorted(unclassified_funds),
            "available_identifiers": sorted({row["identifier"] for row in holdings}),
            "available_sectors": sorted(
                {row["category_or_sector"] for row in holdings}
            ),
            "overlapping_categories": [
                {
                    "category": category,
                    "fund_count": len(funds_by_category[category]),
                    "identifiers": sorted(funds_by_category[category]),
                    "flagged": len(funds_by_category[category]) >= 2,
                }
                for category in sorted(funds_by_category)
            ],
        }
    )


def _return_metrics(
    portfolio_id: str,
    asset_type_filters: Optional[list[str]],
    identifier_filters: Optional[list[str]],
    sector_filters: Optional[list[str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None, float, float]:
    holdings, selected, empty = _slice_result(
        portfolio_id,
        asset_type_filters,
        identifier_filters,
        sector_filters,
    )
    if empty is not None:
        return holdings, selected, empty, 0.0, 0.0
    invested = sum(_invested(holding) for holding in selected)
    current_value = _current_total(selected)
    return holdings, selected, None, invested, current_value


@tool(args_schema=_BasePortfolioInput)
def get_absolute_gain_loss(
    portfolio_id: str,
    asset_type_filters: Optional[
        list[Literal["Equity", "Mutual Fund", "FD", "Govt Security"]]
    ] = None,
    identifier_filters: Optional[list[str]] = None,
    sector_filters: Optional[list[str]] = None,
) -> str:
    """Calculate absolute gain or loss for the filtered slice."""
    _, selected, empty, invested, current_value = _return_metrics(
        portfolio_id, asset_type_filters, identifier_filters, sector_filters
    )
    if empty is not None:
        return _json(empty)
    return _json(
        {
            "status": "ok",
            "denominator": "filtered_slice",
            "invested": invested,
            "current_value": current_value,
            "absolute_gain_loss": current_value - invested,
        }
    )


@tool(args_schema=_BasePortfolioInput)
def get_absolute_return_pct(
    portfolio_id: str,
    asset_type_filters: Optional[
        list[Literal["Equity", "Mutual Fund", "FD", "Govt Security"]]
    ] = None,
    identifier_filters: Optional[list[str]] = None,
    sector_filters: Optional[list[str]] = None,
) -> str:
    """Calculate absolute return percentage for the filtered slice."""
    _, selected, empty, invested, current_value = _return_metrics(
        portfolio_id, asset_type_filters, identifier_filters, sector_filters
    )
    if empty is not None:
        return _json(empty)
    return _json(
        {
            "status": "ok",
            "denominator": "filtered_slice",
            "invested": invested,
            "current_value": current_value,
            "absolute_return_pct": (
                (current_value - invested) / invested * 100 if invested else None
            ),
        }
    )


@tool(args_schema=_BasePortfolioInput)
def get_cagr(
    portfolio_id: str,
    asset_type_filters: Optional[
        list[Literal["Equity", "Mutual Fund", "FD", "Govt Security"]]
    ] = None,
    identifier_filters: Optional[list[str]] = None,
    sector_filters: Optional[list[str]] = None,
) -> str:
    """Calculate invested-value-weighted CAGR for mature holdings in the slice."""
    _, selected, empty = _slice_result(
        portfolio_id, asset_type_filters, identifier_filters, sector_filters
    )
    if empty is not None:
        return _json(empty)

    today = _today()
    mature = []
    excluded_identifiers = []
    for holding in selected:
        buy_date = _buy_date(holding)
        if buy_date is None:
            excluded_identifiers.append(holding["identifier"])
            continue
        days_held = (today - buy_date).days
        invested = _invested(holding)
        if days_held >= config.CAGR_MIN_DAYS and invested > 0:
            current_value = float(holding["current_value"])
            cagr = (
                ((current_value / invested) ** (365 / days_held) - 1) * 100
                if current_value > 0
                else -100.0
            )
            mature.append((holding, invested, days_held, cagr))
    if not mature:
        return _json(
            {
                "status": "ok",
                "denominator": "filtered_slice",
                "cagr_pct": None,
                "excluded_identifiers": sorted(excluded_identifiers),
                "reason": (
                    "No holding with a known purchase date and positive invested value "
                    "in the slice is at least 365 days old."
                    if excluded_identifiers
                    else "No holding in the slice is at least 365 days old."
                ),
            }
        )

    total_invested = sum(item[1] for item in mature)
    weighted_cagr = sum(item[1] * item[3] for item in mature) / total_invested
    return _json(
        {
            "status": "ok",
            "denominator": "filtered_slice",
            "cagr_pct": weighted_cagr,
            "eligible_identifiers": sorted(item[0]["identifier"] for item in mature),
            "eligible_holding_count": len(mature),
            "excluded_identifiers": sorted(excluded_identifiers),
        }
    )


def _xirr(holdings: list[dict[str, Any]], today: date) -> float | None:
    dated_holdings = [
        (buy_date, item)
        for item in holdings
        if (buy_date := _buy_date(item)) is not None
    ]
    if not dated_holdings:
        return None
    start_date = min(item[0] for item in dated_holdings)
    if (today - start_date).days < config.XIRR_MIN_DAYS:
        return None

    cash_flows = [
        (buy_date, -_invested(holding))
        for buy_date, holding in dated_holdings
        if _invested(holding) > 0
    ]
    current_value = _current_total([item for _, item in dated_holdings])
    if not cash_flows or current_value <= 0:
        return None
    cash_flows.append((today, current_value))

    def npv(rate: float) -> float:
        return sum(
            amount / (1 + rate) ** ((flow_date - start_date).days / 365)
            for flow_date, amount in cash_flows
        )

    low = -0.999999
    high = 1.0
    low_value = npv(low)
    high_value = npv(high)
    while high_value > 0 and high < 1_000_000:
        high *= 2
        high_value = npv(high)
    if low_value * high_value > 0:
        return None

    for _ in range(200):
        middle = (low + high) / 2
        middle_value = npv(middle)
        if abs(middle_value) < 1e-10:
            return middle * 100
        if middle_value > 0:
            low = middle
        else:
            high = middle
    result = (low + high) / 2
    return result * 100 if math.isfinite(result) else None


@tool(args_schema=_BasePortfolioInput)
def get_xirr(
    portfolio_id: str,
    asset_type_filters: Optional[
        list[Literal["Equity", "Mutual Fund", "FD", "Govt Security"]]
    ] = None,
    identifier_filters: Optional[list[str]] = None,
    sector_filters: Optional[list[str]] = None,
) -> str:
    """Calculate annualized XIRR for dated cash flows in the filtered slice."""
    _, selected, empty = _slice_result(
        portfolio_id, asset_type_filters, identifier_filters, sector_filters
    )
    if empty is not None:
        return _json(empty)
    xirr_pct = _xirr(selected, _today())
    excluded_identifiers = sorted(
        holding["identifier"] for holding in selected if _buy_date(holding) is None
    )
    return _json(
        {
            "status": "ok",
            "denominator": "filtered_slice",
            "xirr_pct": xirr_pct,
            "excluded_identifiers": excluded_identifiers,
            "reason": (
                "Purchase dates are missing, the dated slice spans under 30 days, "
                "or cash flows have no finite XIRR."
                if xirr_pct is None and excluded_identifiers
                else "Slice span is under 30 days or cash flows have no finite XIRR."
                if xirr_pct is None
                else "Holdings without purchase dates are excluded from this XIRR."
                if excluded_identifiers
                else None
            ),
        }
    )


@tool(args_schema=_AlignmentToolInput)
def get_profile_alignment(
    portfolio_id: str,
    horizon: Optional[Literal["<2 yrs", "2-5 yrs", "5+ yrs"]] = None,
    risk_comfort: Optional[
        Literal["Conservative", "Moderate", "Aggressive"]
    ] = None,
) -> str:
    """Assess every supplied profile setting against full-portfolio equity weight."""
    holdings = _load(portfolio_id)
    equity_pct = _current_equity_pct(holdings) if holdings else None
    settings = (
        (
            "horizon",
            horizon,
            config.HORIZON_EQUITY_CEILING_PCT if horizon == "<2 yrs" else None,
        ),
        (
            "risk_comfort",
            risk_comfort,
            config.RISK_CEILINGS[risk_comfort] if risk_comfort is not None else None,
        ),
    )
    checks = [
        {
            "setting": setting,
            "value": value,
            "threshold_pct": threshold,
            "flagged": (
                equity_pct is not None
                and threshold is not None
                and equity_pct > threshold
            ),
        }
        for setting, value, threshold in settings
        if value is not None
    ]
    return _json(
        {
            "status": (
                "empty" if not holdings
                else "not_assessed" if equity_pct is None or not checks
                else "ok"
            ),
            "denominator": "full_portfolio",
            "equity_weight_pct": equity_pct,
            "checks": checks,
            "overall_flagged": any(check["flagged"] for check in checks),
        }
    )


@tool(args_schema=_AlignmentToolInput)
def get_horizon_alignment(
    portfolio_id: str,
    horizon: Optional[Literal["<2 yrs", "2-5 yrs", "5+ yrs"]] = None,
    risk_comfort: Optional[
        Literal["Conservative", "Moderate", "Aggressive"]
    ] = None,
) -> str:
    """Compare full-portfolio equity weight with the stated investment horizon."""
    holdings = _load(portfolio_id)
    if not holdings:
        return _json(_empty_result(holdings))
    equity_pct = _current_equity_pct(holdings)
    if horizon is None or equity_pct is None:
        return _json(
            {
                "status": "not_assessed",
                "denominator": "full_portfolio",
                "equity_weight_pct": equity_pct,
                "horizon": horizon,
            }
        )
    threshold_pct = config.HORIZON_EQUITY_CEILING_PCT
    flagged = horizon == "<2 yrs" and equity_pct > threshold_pct
    return _json(
        {
            "status": "ok",
            "denominator": "full_portfolio",
            "equity_weight_pct": equity_pct,
            "horizon": horizon,
            "threshold_pct": threshold_pct,
            "flagged": flagged,
        }
    )


@tool(args_schema=_AlignmentToolInput)
def get_risk_comfort_alignment(
    portfolio_id: str,
    horizon: Optional[Literal["<2 yrs", "2-5 yrs", "5+ yrs"]] = None,
    risk_comfort: Optional[
        Literal["Conservative", "Moderate", "Aggressive"]
    ] = None,
) -> str:
    """Compare full-portfolio equity weight with the stated risk comfort ceiling."""
    holdings = _load(portfolio_id)
    if not holdings:
        return _json(_empty_result(holdings))
    equity_pct = _current_equity_pct(holdings)
    if risk_comfort is None or equity_pct is None:
        return _json(
            {
                "status": "not_assessed",
                "denominator": "full_portfolio",
                "equity_weight_pct": equity_pct,
                "risk_comfort": risk_comfort,
            }
        )
    threshold_pct = config.RISK_CEILINGS[risk_comfort]
    return _json(
        {
            "status": "ok",
            "denominator": "full_portfolio",
            "equity_weight_pct": equity_pct,
            "risk_comfort": risk_comfort,
            "threshold_pct": threshold_pct,
            "flagged": equity_pct > threshold_pct,
        }
    )


PORTFOLIO_TOOLS = (
    get_total_invested,
    get_current_value,
    get_asset_allocation,
    get_single_holding_weight,
    get_sector_concentration,
    get_mf_category_overlap,
    get_absolute_gain_loss,
    get_absolute_return_pct,
    get_cagr,
    get_xirr,
    get_profile_alignment,
)
