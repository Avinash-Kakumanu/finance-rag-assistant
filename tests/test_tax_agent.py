import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src import config
from src.agents import nodes, tax_tools
from src.agents.state import AgentTask, OrchestratorDecision
from src.schemas import TaxEducationInput


def _lookup(**kwargs):
    return json.loads(tax_tools.lookup_tax_education.invoke(kwargs))


def _call(name, args, call_id):
    return {"name": name, "args": args, "id": call_id}


def _tax_state(messages, user_text="", profile=None):
    return {
        "messages": messages, "tax_user_text": user_text,
        "tax_current_query": user_text, "tax_profile": profile or {},
    }


def test_equity_rules_and_example_exemption_assumptions():
    result = _lookup(topic="equity", example_asset="stock", profit_inr=200000, holding_months=14)
    rules = result["rules"]["equity"]
    example = result["example"]
    assert rules["long_term_after_months"] == 12
    assert rules["annual_aggregate_exemption_inr"] == 125000
    assert rules["long_term_rate_pct"] == 12.5
    assert rules["short_term_rate_pct"] == 20
    assert example["taxable_gain_inr"] == 75000
    assert example["illustrative_base_tax_inr"] == 9375
    assert "unused" in example["assumptions"]
    assert "cess" in example["assumptions"]
    assert "shared" in rules["conditions"]


def test_equity_boundary_is_short_term_at_twelve_months():
    result = _lookup(topic="equity", example_asset="equity_fund", profit_inr=200000, holding_months=12)
    assert result["example"]["holding_category"] == "short_term"
    assert result["example"]["assumed_unused_exemption_inr"] == 0
    assert result["example"]["illustrative_base_tax_inr"] == 40000


def test_ltcg_gain_below_unused_exemption_has_zero_illustrative_base_tax():
    result = _lookup(topic="equity", example_asset="stock", profit_inr=100000, holding_months=13)
    assert result["example"]["illustrative_base_tax_inr"] == 0


def test_debt_fund_and_fd_examples_do_not_invent_slab_rates():
    for asset in ("debt_fund", "fd"):
        result = _lookup(topic="mutual_funds", example_asset=asset, profit_inr=5000, holding_months=24)
        assert result["example"]["status"] == "not_calculated"
        assert "illustrative_base_tax_inr" not in result["example"]
    assert "acquisition date" in result["rules"]["mutual_funds"]["debt"]


def test_fd_thresholds_lockins_regimes_and_goal_clash():
    result = _lookup(topic="elss", goal_years=2, tax_system="New Tax System")
    rules = result["rules"]
    assert rules["elss"]["lock_in_years"] == 3
    assert "Each ELSS instalment" in rules["elss"]["note"]
    assert rules["fd"]["tax_saver_lock_in_years"] == 5
    assert rules["fd"]["tds_general_inr"] == 50000
    assert rules["fd"]["tds_senior_inr"] == 100000
    assert "not a tax-free allowance" in rules["fd"]["note"]
    assert "may qualify" in rules["tax_regimes"]["old"]
    assert "unavailable" in rules["tax_regimes"]["new"]
    assert result["goal_lock_in"]["elss_clash"] is True
    assert result["goal_lock_in"]["tax_saver_fd_clash"] is True
    boundary = _lookup(topic="elss", goal_years=3)["goal_lock_in"]
    assert boundary["elss_clash"] is False
    assert boundary["tax_saver_fd_clash"] is True


def test_switch_is_a_redemption_and_new_purchase():
    text = _lookup(topic="switch")["rules"]["switch"]["note"]
    assert "sells" in text
    assert "buys" in text
    assert "trigger capital-gains tax" in text


@pytest.mark.parametrize("topic", ["portfolio_tax", "itr_filing", "salary_tax", "crypto", "real_estate", "regime_advice"])
def test_out_of_scope_topics_are_not_covered(topic):
    assert _lookup(topic=topic)["status"] == "not_covered"


def test_example_requires_user_inputs_and_rejects_nonfinite_values():
    result = _lookup(topic="equity", example_asset="stock", profit_inr=5000)
    assert result["status"] == "needs_input"
    assert result["missing_fields"] == ["holding_months"]
    with pytest.raises(ValueError):
        TaxEducationInput(profit_inr=float("nan"))


def test_tax_model_passes_zero_temperature_and_tools(monkeypatch):
    calls = []

    def generate(_self, _messages, stop=None, run_manager=None, **kwargs):
        calls.append(kwargs)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Answer."))])

    monkeypatch.setattr(type(config.llm), "_generate", generate)
    nodes.tax_llm.invoke([HumanMessage(content="Explain tax.")])
    assert calls[0]["temperature"] == 0
    assert {tool["function"]["name"] for tool in calls[0]["tools"]} == {
        "lookup_tax_education", "submit_tax_analysis",
    }


def test_tax_numeric_gate_rejects_invented_rates_and_accepts_tool_numbers():
    result = _lookup(topic="equity")
    base = [
        HumanMessage(content="Explain stock tax."),
        AIMessage(content="", tool_calls=[_call("lookup_tax_education", {"topic": "equity"}, "lookup")]),
        ToolMessage(content=json.dumps(result), tool_call_id="lookup"),
    ]
    bad = AIMessage(content="", tool_calls=[_call("submit_tax_analysis", {"summary": "The rate is 99%."}, "bad")])
    reply = nodes.tax_tools_node(_tax_state([*base, bad]))["messages"][0]
    assert "99" in json.loads(reply.content)["error"]
    good = AIMessage(content="", tool_calls=[_call(
        "submit_tax_analysis", {"summary": "The short-term rate is 20%."}, "good",
    )])
    payload = json.loads(nodes.tax_tools_node(_tax_state([*base, good]))["messages"][0].content)
    assert payload["status"] == "submitted"
    assert config.TAX_DISCLAIMER in payload["summary"]


def test_incomplete_secondary_lookup_preserves_verified_answer_and_requests_details():
    completed = _lookup(topic="overview", example_asset="stock", profit_inr=200000, holding_months=14)
    incomplete = _lookup(topic="fd", example_asset="fd", profit_inr=200000)
    messages = [
        HumanMessage(content="Explain stock and FD tax."),
        AIMessage(content="", tool_calls=[
            _call("lookup_tax_education", {}, "stock"),
            _call("lookup_tax_education", {}, "fd"),
        ]),
        ToolMessage(content=json.dumps(completed), tool_call_id="stock"),
        ToolMessage(content=json.dumps(incomplete), tool_call_id="fd"),
    ]
    submission = AIMessage(content="", tool_calls=[_call(
        "submit_tax_analysis",
        {"summary": "The illustrative stock tax is ₹9,375. FD interest is taxed at the income tax slab."},
        "submit",
    )])
    payload = json.loads(nodes.tax_tools_node(_tax_state([*messages, submission]))["messages"][0].content)
    assert payload["status"] == "submitted"
    assert "₹9,375" in payload["summary"]
    assert "income tax slab" in payload["summary"]
    assert "holding months" in payload["summary"]
    assert config.TAX_DISCLAIMER in payload["summary"]

    invalid = AIMessage(content="", tool_calls=[_call(
        "submit_tax_analysis", {"summary": "The FD tax is ₹99,999."}, "invalid",
    )])
    rejected = json.loads(nodes.tax_tools_node(_tax_state([*messages, invalid]))["messages"][0].content)
    assert rejected["status"] == "error"


def test_incomplete_lookup_alone_still_requests_missing_inputs():
    incomplete = _lookup(topic="equity", example_asset="stock", profit_inr=200000)
    messages = [
        HumanMessage(content="Explain stock tax."),
        AIMessage(content="", tool_calls=[_call("lookup_tax_education", {}, "lookup")]),
        ToolMessage(content=json.dumps(incomplete), tool_call_id="lookup"),
        AIMessage(content="", tool_calls=[_call(
            "submit_tax_analysis", {"summary": "I can calculate this."}, "submit",
        )]),
    ]
    payload = json.loads(nodes.tax_tools_node(_tax_state(messages))["messages"][0].content)
    assert "holding_months" in payload["summary"]
    assert "I can calculate this" not in payload["summary"]


def test_tax_gate_rejects_invented_chart_value():
    result = _lookup(topic="equity")
    chart = {
        "chart_type": "bar", "title": "Rates", "unit": "pct",
        "data": [{"label": "Value", "value": 99}], "caption": "Example",
    }
    messages = [
        HumanMessage(content="Explain stock tax."),
        AIMessage(content="", tool_calls=[_call("lookup_tax_education", {}, "lookup")]),
        ToolMessage(content=json.dumps(result), tool_call_id="lookup"),
        AIMessage(content="", tool_calls=[_call("submit_tax_analysis", {
            "summary": "A comparison.", "output_type": "charts", "charts": [chart],
        }, "submit")]),
    ]
    assert json.loads(nodes.tax_tools_node(_tax_state(messages))["messages"][0].content)["status"] == "error"


def test_tax_gate_rejects_non_rate_number_used_as_rate_and_lakh_scaling():
    result = _lookup(topic="equity", example_asset="stock", profit_inr=200000, holding_months=14)
    base = [
        HumanMessage(content="Explain stock tax."),
        AIMessage(content="", tool_calls=[_call("lookup_tax_education", {}, "lookup")]),
        ToolMessage(content=json.dumps(result), tool_call_id="lookup"),
    ]
    for summary in ("The tax rate is 14%.", "The tax is 20 lakh."):
        message = AIMessage(content="", tool_calls=[_call("submit_tax_analysis", {"summary": summary}, "submit")])
        payload = json.loads(nodes.tax_tools_node(_tax_state([*base, message]))["messages"][0].content)
        assert payload["status"] == "error"


def test_tax_lookup_requires_user_supplied_example_inputs():
    args = {"topic": "equity", "example_asset": "stock", "profit_inr": 200000, "holding_months": 14}
    message = AIMessage(content="", tool_calls=[_call("lookup_tax_education", args, "lookup")])
    rejected = nodes.tax_tools_node(_tax_state(
        [HumanMessage(content="Explain tax."), message], user_text="Explain stock tax."
    ))["messages"][0]
    assert "profit_inr" in json.loads(rejected.content)["error"]
    accepted = nodes.tax_tools_node(_tax_state(
        [HumanMessage(content="Explain tax."), message], user_text="Profit ₹2 lakh after 14 months."
    ))["messages"][0]
    assert json.loads(accepted.content)["example"]["illustrative_base_tax_inr"] == 9375


def test_tax_budget_blocks_extra_lookups_but_allows_submission():
    calls = [_call("lookup_tax_education", {"topic": "equity"}, f"tax-{index}")
             for index in range(config.TAX_MAX_TOOL_CALLS + 1)]
    calls.append(_call("submit_tax_analysis", {"summary": "The short-term rate is 20%."}, "submit"))
    replies = nodes.tax_tools_node(_tax_state([
        HumanMessage(content="Explain tax."), AIMessage(content="", tool_calls=calls),
    ]))["messages"]
    assert all(json.loads(reply.content)["status"] == "ok" for reply in replies[:config.TAX_MAX_TOOL_CALLS])
    assert "budget" in json.loads(replies[-2].content)["error"]
    assert json.loads(replies[-1].content)["status"] == "submitted"


def test_out_of_scope_query_cannot_be_overridden_by_model_topic():
    message = AIMessage(content="", tool_calls=[_call("lookup_tax_education", {"topic": "equity"}, "lookup")])
    reply = nodes.tax_tools_node(_tax_state(
        [HumanMessage(content="Calculate my uploaded portfolio tax bill."), message],
        user_text="Calculate my uploaded portfolio tax bill.",
    ))["messages"][0]
    assert json.loads(reply.content)["status"] == "not_covered"


def test_tax_profile_is_read_only_and_trace_is_compacted(monkeypatch):
    class Model:
        def __init__(self):
            self.calls = 0

        def invoke(self, _messages):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(content="", tool_calls=[_call("lookup_tax_education", {"topic": "elss"}, "lookup")])
            return AIMessage(content="", tool_calls=[_call(
                "submit_tax_analysis", {"summary": "The ELSS lock-in is 3 years."}, "submit",
            )])

    monkeypatch.setattr(nodes, "tax_llm", Model())
    prior = [HumanMessage(content=f"old {i}", id=f"old-{i}") for i in range(config.TAX_TRACE_MAX_MESSAGES)]
    profile = {"tax_system": "New Tax System", "active_goal": {"years": 2}}
    command = nodes.tax_agent({
        "user_query": "Explain ELSS.", "task_description": "Explain.", "qa_messages": [],
        "tax_messages": prior, "user_profile": profile,
    })
    assert "user_profile" not in command.update
    assert profile["active_goal"]["years"] == 2
    assert len([message for message in command.update["tax_messages"] if isinstance(message, RemoveMessage)]) == 2
    assert config.TAX_DISCLAIMER in command.update["agent_results"][0]["structured_output"]["summary"]


def test_repeated_tax_gate_failures_terminate_safely(monkeypatch):
    class Model:
        def __init__(self):
            self.calls = 0

        def invoke(self, _messages):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(content="", tool_calls=[_call("lookup_tax_education", {"topic": "equity"}, "lookup")])
            return AIMessage(content="", tool_calls=[_call(
                "submit_tax_analysis", {"summary": "The rate is 99%."}, f"submit-{self.calls}",
            )])

    model = Model()
    monkeypatch.setattr(nodes, "tax_llm", model)
    command = nodes.tax_agent({"user_query": "Explain tax.", "task_description": "Explain.", "qa_messages": []})
    summary = command.update["agent_results"][0]["structured_output"]["summary"]
    assert model.calls == 1 + config.TAX_NUMERIC_GATE_MAX_RETRIES
    assert "couldn't verify" in summary
    assert "99" not in summary


def test_tax_graph_reads_goal_profile_and_keeps_followup_trace(monkeypatch):
    from src.agents import guardrails, main
    from src.agents.graph import finance_graph

    class Router:
        def invoke(self, _messages):
            return OrchestratorDecision(
                tasks=[AgentTask(agent_name="tax_agent", query="Explain ELSS", task_description="Explain.")],
                requires_synthesis=False,
            )

    class Model:
        def __init__(self):
            self.calls = 0

        def invoke(self, _messages):
            self.calls += 1
            if self.calls % 2:
                return AIMessage(content="", tool_calls=[_call(
                    "lookup_tax_education", {"topic": "elss"}, f"lookup-{self.calls}",
                )])
            return AIMessage(content="", tool_calls=[_call(
                "submit_tax_analysis", {"summary": "The ELSS lock-in is 3 years."}, f"submit-{self.calls}",
            )])

    original = nodes.tax_tools_by_name["lookup_tax_education"]
    captured = []

    class Capture:
        def invoke(self, args):
            captured.append(dict(args))
            return original.invoke(args)

    model = Model()
    monkeypatch.setattr(nodes, "orchestrator_llm", Router())
    monkeypatch.setattr(nodes, "trim_messages", lambda messages, **_kwargs: list(messages))
    monkeypatch.setattr(nodes, "tax_llm", model)
    monkeypatch.setitem(nodes.tax_tools_by_name, "lookup_tax_education", Capture())
    guardrails.clear_response_cache()
    session = main.RAGSession()
    profile = {"tax_system": "New Tax System", "active_goal": {"years": 2}}
    for _ in range(2):
        response = session.ask_with_charts("Explain ELSS", user_profile=profile)
        assert config.TAX_DISCLAIMER in response["final_answer"]
        assert response["charts"] == []
        assert not response.get("active_goal")
    assert model.calls == 4
    assert captured[0]["goal_years"] == 2
    assert captured[0]["tax_system"] == "New Tax System"
    state = finance_graph.get_state({"configurable": {"thread_id": session.thread_id}}).values
    assert len(state["tax_messages"]) == 4
    assert state["user_profile"] == profile
    guardrails.clear_response_cache()


def test_tax_sidebar_passes_selected_system_with_quick_check(monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    from src.agents import main

    calls = []

    class Session:
        def ask_with_charts(self, prompt, **kwargs):
            calls.append((prompt, kwargs))
            return {"final_answer": "Educational tax information.", "output_type": "text", "charts": []}

    monkeypatch.setattr(main, "RAGSession", Session)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
    next(box for box in app.selectbox if box.label == "Tax System").select("New Tax System")
    next(button for button in app.button if button.label == "Switching mutual funds").click().run()
    assert not app.exception
    assert calls[0][1]["user_profile"]["tax_system"] == "New Tax System"
    assert "switch" in calls[0][0].lower()
