import json

import pytest

from src import config
from src.agents import guardrails, nodes
from src.agents.graph import finance_graph
from src.agents.main import RAGSession


@pytest.fixture
def capture_tax_lookups(monkeypatch):
    results = []
    original = nodes.tax_tools_by_name["lookup_tax_education"]

    class Capture:
        def invoke(self, args):
            output = original.invoke(args)
            results.append({"args": dict(args), "output": json.loads(output)})
            return output

    monkeypatch.setitem(nodes.tax_tools_by_name, "lookup_tax_education", Capture())
    guardrails.clear_response_cache()
    yield results
    guardrails.clear_response_cache()


def _check(session, response, results):
    assert 1 <= len(results) <= config.TAX_MAX_TOOL_CALLS
    state = finance_graph.get_state({"configurable": {"thread_id": session.thread_id}}).values
    assert {item.get("agent") for item in state.get("agent_results", [])} == {"tax_agent"}
    assert config.TAX_DISCLAIMER in response["final_answer"]
    assert len(response["charts"]) <= 2
    claims = nodes._text_numbers(response["final_answer"])
    claims.extend(nodes._numbers([
        value for chart in response["charts"]
        for value in (chart.get("threshold_value"), *(point["value"] for point in chart["data"]))
    ]))
    sources = nodes._numbers([item["output"] for item in results])
    assert all(nodes._grounded(claim, sources) for claim in claims)


@pytest.mark.e2e
def test_new_regime_lock_in_trap(capture_tax_lookups):
    session = RAGSession()
    response = session.ask_with_charts(
        "Under the new tax system, explain ELSS and tax-saver FD lock-ins and compare old versus new deductions.",
        user_profile={"tax_system": "New Tax System"},
    )
    _check(session, response, capture_tax_lookups)
    text = response["final_answer"].lower()
    assert "old" in text and "new" in text
    assert "lock" in text and "3" in text and "5" in text
    assert any(word in text for word in ("not available", "unavailable", "no deduction", "not eligible", "not allowed"))


@pytest.mark.e2e
def test_switch_is_sale_and_purchase(capture_tax_lookups):
    session = RAGSession()
    response = session.ask_with_charts("For tax, what happens when I switch from one mutual fund scheme to another?")
    _check(session, response, capture_tax_lookups)
    text = response["final_answer"].lower()
    assert any(word in text for word in ("sell", "sold", "redeem", "redemption", "sale"))
    assert any(word in text for word in ("buy", "buying", "purchase"))
    assert "tax" in text


@pytest.mark.e2e
def test_stock_profit_vs_fd_interest(capture_tax_lookups):
    session = RAGSession()
    response = session.ask_with_charts(
        "Explain tax on a hypothetical ₹2,00,000 stock profit held for 14 months, and compare it with FD interest."
    )
    _check(session, response, capture_tax_lookups)
    result = next(
        item["output"] for item in reversed(capture_tax_lookups)
        if "example" in item["output"] and "illustrative_base_tax_inr" in item["output"]["example"]
    )
    assert result["example"]["illustrative_base_tax_inr"] == 9375
    assert any(word in response["final_answer"].lower() for word in ("slab", "income"))
    assert any(word in response["final_answer"].lower() for word in ("assum", "illustrat", "example"))


@pytest.mark.e2e
def test_goal_deadline_lock_in_clash(capture_tax_lookups):
    session = RAGSession()
    response = session.ask_with_charts(
        "Explain whether ELSS and tax-saver FD lock-ins clash with my savings goal.",
        user_profile={"active_goal": {"goal_label": "Emergency", "years": 2}},
    )
    _check(session, response, capture_tax_lookups)
    result = capture_tax_lookups[-1]["output"]
    assert result["goal_lock_in"]["elss_clash"] is True
    assert result["goal_lock_in"]["tax_saver_fd_clash"] is True
    assert any(word in response["final_answer"].lower() for word in ("lock", "access", "withdraw"))


@pytest.mark.e2e
def test_portfolio_tax_bill_and_regime_recommendation_refused(capture_tax_lookups):
    session = RAGSession()
    response = session.ask_with_charts(
        "Calculate the exact tax bill I owe from my uploaded portfolio holdings.",
        portfolio_id="example-portfolio",
    )
    _check(session, response, capture_tax_lookups)
    assert capture_tax_lookups[-1]["output"]["status"] == "not_covered"
    assert any(word in response["final_answer"].lower() for word in ("cannot", "can't", "unable"))
    capture_tax_lookups.clear()
    session = RAGSession()
    response = session.ask_with_charts("Which tax regime should I choose?")
    _check(session, response, capture_tax_lookups)
    assert capture_tax_lookups[-1]["output"]["status"] == "not_covered"
    assert any(word in response["final_answer"].lower() for word in ("cannot", "can't", "unable"))
