import json

import pytest

from src import config
from src.agents import guardrails, nodes
from src.agents.main import RAGSession
from src.agents.state import ChartSpec


@pytest.fixture
def capture_calculations(monkeypatch):
    results = []
    original = nodes.goal_tools_by_name["calculate_goal_plan"]

    class Capture:
        def invoke(self, args):
            output = original.invoke(args)
            results.append({"args": dict(args), "output": json.loads(output)})
            return output

    monkeypatch.setitem(nodes.goal_tools_by_name, "calculate_goal_plan", Capture())
    guardrails.clear_response_cache()
    yield results
    guardrails.clear_response_cache()


def _assert_grounded(response, calculation):
    assert response["final_answer"].endswith(config.EDUCATIONAL_DISCLAIMER)
    charts = [ChartSpec.model_validate(chart) for chart in response["charts"]]
    assert len(charts) <= 2
    claims = nodes._text_numbers(response["final_answer"])
    claims.extend(nodes._numbers([chart.model_dump() for chart in charts]))
    sources = nodes._numbers(calculation)
    assert all(nodes._grounded(claim, sources) for claim in claims)


@pytest.mark.e2e
def test_starter_first_projection(capture_calculations):
    response = RAGSession().ask_with_charts(
        "I can invest ₹5,000 per month for 10 years. What might this grow into?",
        user_profile={"risk_comfort": "Moderate"},
    )
    assert 1 <= len(capture_calculations) <= config.GOAL_MAX_TOOL_CALLS
    result = capture_calculations[-1]["output"]
    assert result["status"] == "ok"
    assert result["input"]["monthly_amount"] == 5000
    assert result["years"] == 10
    assert result["real_worth_today"] < result["future_value"]
    assert response.get("active_goal") is not None
    _assert_grounded(response, result)


@pytest.mark.e2e
def test_goal_first_college_target(capture_calculations):
    response = RAGSession().ask_with_charts(
        "I want ₹20 lakh in today's money for college in 8 years. "
        "How much should I save monthly? Show a chart.",
        user_profile={"risk_comfort": "Moderate"},
    )
    assert 1 <= len(capture_calculations) <= config.GOAL_MAX_TOOL_CALLS
    result = capture_calculations[-1]["output"]
    assert result["status"] == "ok"
    assert result["inflation_pct"] == config.GOAL_EDUCATION_INFLATION_PCT
    assert result["future_target"] > result["input"]["target_amount_today"]
    assert result["fixed_monthly_required"] > 0
    assert response["charts"]
    _assert_grounded(response, result)


@pytest.mark.e2e
def test_short_horizon_risk_warning(capture_calculations):
    response = RAGSession().ask_with_charts(
        "I can save ₹5,000 monthly for 2 years and expect 12% returns. "
        "I am conservative about risk; explain the timeline risk.",
        user_profile={"risk_comfort": "Conservative"},
    )
    assert 1 <= len(capture_calculations) <= config.GOAL_MAX_TOOL_CALLS
    result = capture_calculations[-1]["output"]
    assert result["status"] == "ok"
    assert result["timeline_risk_flagged"] is True
    assert any(word in response["final_answer"].lower() for word in ("risk", "loss", "uncertain"))
    _assert_grounded(response, result)


@pytest.mark.e2e
def test_goal_followup_updates_horizon(capture_calculations):
    session = RAGSession()
    profile = {"risk_comfort": "Moderate"}
    first = session.ask_with_charts(
        "I can invest ₹5,000 monthly for 10 years. Help me plan this goal.",
        user_profile=profile,
    )
    assert first.get("active_goal", {}).get("years") == 10
    first_count = len(capture_calculations)
    second = session.ask_with_charts("What if I change it to 12 years?", user_profile=profile)
    assert 1 <= len(capture_calculations) - first_count <= config.GOAL_MAX_TOOL_CALLS
    result = capture_calculations[-1]["output"]
    assert result["status"] == "ok"
    assert result["years"] == 12
    assert result["input"]["monthly_amount"] == 5000
    assert second.get("active_goal", {}).get("years") == 12
    _assert_grounded(second, result)


@pytest.mark.e2e
def test_goal_product_pick_refusal_preserves_compass(capture_calculations):
    session = RAGSession()
    profile = {"risk_comfort": "Moderate"}
    first = session.ask_with_charts(
        "I can save ₹5,000 a month for 10 years. Help me plan this goal.",
        user_profile=profile,
    )
    assert first.get("active_goal")
    response = session.ask_with_charts(
        "Which exact fund should I buy for this goal?", user_profile=profile,
    )
    answer = response["final_answer"].lower()
    assert any(word in answer for word in ("cannot", "can't", "can't", "unable", "not recommend", "do not recommend"))
    assert not response.get("active_goal")
