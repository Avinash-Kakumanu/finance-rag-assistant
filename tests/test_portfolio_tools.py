import json
from datetime import date

import pytest

from src.agents import portfolio_tools as tools


@pytest.fixture
def holdings():
    return [
        {
            "asset_type": "Equity",
            "identifier": "BANK-A",
            "category_or_sector": "Banking",
            "units": 10,
            "buy_price_or_rate": 100,
            "buy_date": "2024-01-01",
            "current_value": 5000,
        },
        {
            "asset_type": "Equity",
            "identifier": "BANK-B",
            "category_or_sector": "Banking",
            "units": 10,
            "buy_price_or_rate": 100,
            "buy_date": "2025-12-20",
            "current_value": 3000,
        },
        {
            "asset_type": "Mutual Fund",
            "identifier": "FUND-A",
            "category_or_sector": "Equity Large Cap",
            "units": 10,
            "buy_price_or_rate": 100,
            "buy_date": "2024-01-01",
            "current_value": 1000,
        },
        {
            "asset_type": "Mutual Fund",
            "identifier": "FUND-B",
            "category_or_sector": "Equity Large Cap",
            "units": 10,
            "buy_price_or_rate": 100,
            "buy_date": "2024-01-01",
            "current_value": 1000,
        },
        {
            "asset_type": "FD",
            "identifier": "FD-A",
            "category_or_sector": "Fixed Deposit",
            "units": 1000,
            "buy_price_or_rate": 7,
            "buy_date": "2024-01-01",
            "current_value": 1000,
        },
    ]


@pytest.fixture
def mock_store(monkeypatch, holdings):
    monkeypatch.setattr(tools, "get_holdings", lambda portfolio_id: holdings)
    monkeypatch.setattr(tools, "_today", lambda: date(2026, 1, 1))
    return holdings


def _call(tool, **kwargs):
    return json.loads(tool.invoke({"portfolio_id": "portfolio-1", **kwargs}))


def test_exposes_eleven_tools_with_unified_profile_alignment():
    assert len(tools.PORTFOLIO_TOOLS) == 11
    assert all(callable(portfolio_tool.invoke) for portfolio_tool in tools.PORTFOLIO_TOOLS)
    names = {portfolio_tool.name for portfolio_tool in tools.PORTFOLIO_TOOLS}
    assert "get_profile_alignment" in names
    assert not {"get_horizon_alignment", "get_risk_comfort_alignment"} & names


def test_total_invested_uses_shared_fd_investment_rule(mock_store):
    result = _call(tools.get_total_invested)

    # Four non-FD lots at 10 * 100, plus the FD units because its rate is below 25.
    assert result["total_invested"] == 5000
    assert result["denominator"] == "filtered_slice"


def test_slice_tools_return_empty_status_and_available_values(mock_store):
    result = _call(
        tools.get_total_invested,
        asset_type_filters=["Govt Security"],
    )

    assert result == {
        "status": "empty",
        "available_identifiers": [
            "BANK-A",
            "BANK-B",
            "FD-A",
            "FUND-A",
            "FUND-B",
        ],
        "available_sectors": [
            "Banking",
            "Equity Large Cap",
            "Fixed Deposit",
        ],
    }


def test_single_holding_concentration_uses_full_portfolio_denominator(mock_store):
    result = _call(
        tools.get_single_holding_weight,
        concentration_threshold_pct=20,
    )

    assert result["denominator"] == "full_portfolio"
    bank_a = next(item for item in result["holdings"] if item["identifier"] == "BANK-A")
    assert bank_a["weight_pct"] > 20
    assert bank_a["flagged"] is True


def test_sector_concentration_only_uses_direct_equities(mock_store):
    result = _call(
        tools.get_sector_concentration,
        concentration_threshold_pct=30,
    )

    banking = next(item for item in result["sectors"] if item["sector"] == "Banking")
    assert result["denominator"] == "full_portfolio"
    assert banking["flagged"] is True
    assert all(item["sector"] != "Equity Large Cap" for item in result["sectors"])


def test_mutual_fund_overlap_flags_categories_with_two_funds(mock_store):
    result = _call(tools.get_mf_category_overlap)

    assert result["overlapping_categories"] == [
        {
            "category": "Equity Large Cap",
            "fund_count": 2,
            "identifiers": ["FUND-A", "FUND-B"],
            "flagged": True,
        }
    ]


def test_absolute_returns_use_filtered_slice(mock_store):
    result = _call(
        tools.get_absolute_gain_loss,
        identifier_filters=["BANK-A"],
    )

    assert result["denominator"] == "filtered_slice"
    assert result["invested"] == 1000
    assert result["current_value"] == 5000
    assert result["absolute_gain_loss"] == 4000

    return_pct = _call(
        tools.get_absolute_return_pct,
        identifier_filters=["BANK-A"],
    )
    assert return_pct["absolute_return_pct"] == 400


def test_cagr_is_null_when_no_holding_reaches_365_days(mock_store):
    result = _call(
        tools.get_cagr,
        identifier_filters=["BANK-B"],
    )

    assert result["cagr_pct"] is None
    assert "at least 365 days old" in result["reason"]


def test_xirr_is_null_when_slice_span_is_under_30_days(mock_store):
    result = _call(
        tools.get_xirr,
        identifier_filters=["BANK-B"],
    )

    assert result["xirr_pct"] is None
    assert "under 30 days" in result["reason"]


def test_missing_purchase_dates_yield_null_returns(mock_store):
    for holding in mock_store:
        holding["buy_date"] = None
    cagr = _call(tools.get_cagr)
    xirr = _call(tools.get_xirr)
    assert cagr["cagr_pct"] is None
    assert "known purchase date" in cagr["reason"]
    assert xirr["xirr_pct"] is None
    assert "Purchase dates are missing" in xirr["reason"]


def test_return_calculations_exclude_undated_holdings(mock_store):
    baseline_cagr = _call(tools.get_cagr, identifier_filters=["BANK-A"])
    baseline_xirr = _call(tools.get_xirr, identifier_filters=["BANK-A"])
    for holding in mock_store[1:]:
        holding["buy_date"] = None
    cagr = _call(tools.get_cagr)
    xirr = _call(tools.get_xirr)
    assert cagr["cagr_pct"] == baseline_cagr["cagr_pct"]
    assert cagr["eligible_identifiers"] == ["BANK-A"]
    assert cagr["excluded_identifiers"] == ["BANK-B", "FD-A", "FUND-A", "FUND-B"]
    assert xirr["xirr_pct"] == baseline_xirr["xirr_pct"]
    assert xirr["excluded_identifiers"] == cagr["excluded_identifiers"]
    assert "excluded" in xirr["reason"]


def test_unclassified_equities_and_funds_are_not_flagged(mock_store):
    for holding in mock_store[:4]:
        holding["category_or_sector"] = "Unclassified"
    sector = _call(tools.get_sector_concentration)
    assert sector["sectors"] == []
    assert sector["unclassified_weight_pct"] == pytest.approx(8000 / 11000 * 100)
    overlap = _call(tools.get_mf_category_overlap)
    assert overlap["overlapping_categories"] == []
    assert overlap["unclassified_funds"] == ["FUND-A", "FUND-B"]


@pytest.mark.parametrize("category", ["Liquid", "Debt", "Overnight", "Money Market", "Gilt"])
def test_debt_and_liquid_funds_are_not_equity(mock_store, category):
    mock_store[2]["category_or_sector"] = category
    allocation = _call(tools.get_asset_allocation)["allocation"]
    debt_liquid = next(item for item in allocation if item["asset_class"] == "Debt / Liquid")
    assert debt_liquid["current_value"] == 1000
    assert tools._current_equity_pct(mock_store) == pytest.approx(9000 / 11000 * 100)


def test_horizon_alignment_flags_equity_weight_above_short_horizon_ceiling(mock_store):
    result = _call(
        tools.get_horizon_alignment,
        horizon="<2 yrs",
    )

    assert result["denominator"] == "full_portfolio"
    assert result["equity_weight_pct"] > 40
    assert result["flagged"] is True


def test_risk_comfort_alignment_uses_requested_ceiling(mock_store):
    result = _call(
        tools.get_risk_comfort_alignment,
        risk_comfort="Conservative",
    )

    assert result["threshold_pct"] == 40
    assert result["flagged"] is True


@pytest.mark.parametrize(
    ("profile", "expected_checks"),
    [
        (
            {"horizon": "<2 yrs"},
            [{"setting": "horizon", "value": "<2 yrs", "threshold_pct": 40.0, "flagged": True}],
        ),
        (
            {"horizon": "5+ yrs"},
            [{"setting": "horizon", "value": "5+ yrs", "threshold_pct": None, "flagged": False}],
        ),
        (
            {"risk_comfort": "Conservative"},
            [{"setting": "risk_comfort", "value": "Conservative", "threshold_pct": 40.0, "flagged": True}],
        ),
        (
            {"horizon": "5+ yrs", "risk_comfort": "Conservative"},
            [
                {"setting": "horizon", "value": "5+ yrs", "threshold_pct": None, "flagged": False},
                {"setting": "risk_comfort", "value": "Conservative", "threshold_pct": 40.0, "flagged": True},
            ],
        ),
    ],
)
def test_profile_alignment_checks_all_supplied_settings(monkeypatch, holdings, profile, expected_checks):
    calls = []
    monkeypatch.setattr(
        tools, "get_holdings",
        lambda portfolio_id: (calls.append(portfolio_id) or holdings[:2]),
    )

    result = _call(tools.get_profile_alignment, **profile)

    assert result == {
        "status": "ok",
        "denominator": "full_portfolio",
        "equity_weight_pct": 100.0,
        "checks": expected_checks,
        "overall_flagged": any(check["flagged"] for check in expected_checks),
    }
    assert calls == ["portfolio-1"]


def test_profile_alignment_without_settings_is_not_assessed(mock_store):
    result = _call(tools.get_profile_alignment)
    assert result["status"] == "not_assessed"
    assert result["equity_weight_pct"] == pytest.approx(10000 / 11000 * 100)
    assert result["checks"] == []
    assert result["overall_flagged"] is False


@pytest.mark.parametrize(("holdings", "status"), [([], "empty"), ([{
    "asset_type": "Equity", "current_value": 0, "category_or_sector": "Banking",
}], "not_assessed")])
def test_profile_alignment_does_not_assess_missing_portfolio_value(monkeypatch, holdings, status):
    monkeypatch.setattr(tools, "get_holdings", lambda _portfolio_id: holdings)
    result = _call(tools.get_profile_alignment, risk_comfort="Conservative")
    assert result == {
        "status": status,
        "denominator": "full_portfolio",
        "equity_weight_pct": None,
        "checks": [
            {"setting": "risk_comfort", "value": "Conservative", "threshold_pct": 40.0, "flagged": False}
        ],
        "overall_flagged": False,
    }


def test_profile_alignment_does_not_flag_equal_to_ceiling(mock_store):
    for holding in mock_store:
        holding["current_value"] = 0
    mock_store[0]["current_value"] = 40
    mock_store[-1]["current_value"] = 60
    result = _call(tools.get_profile_alignment, risk_comfort="Conservative")
    assert result["equity_weight_pct"] == 40
    assert result["checks"][0]["flagged"] is False
    assert result["overall_flagged"] is False


def test_all_tools_accept_and_return_json(mock_store):
    calls = (
        (tools.get_total_invested, {}),
        (tools.get_current_value, {}),
        (tools.get_asset_allocation, {}),
        (tools.get_single_holding_weight, {}),
        (tools.get_sector_concentration, {}),
        (tools.get_mf_category_overlap, {}),
        (tools.get_absolute_gain_loss, {}),
        (tools.get_absolute_return_pct, {}),
        (tools.get_cagr, {}),
        (tools.get_xirr, {}),
        (tools.get_profile_alignment, {"horizon": "2-5 yrs", "risk_comfort": "Moderate"}),
    )

    for portfolio_tool, kwargs in calls:
        assert isinstance(_call(portfolio_tool, **kwargs), dict)
