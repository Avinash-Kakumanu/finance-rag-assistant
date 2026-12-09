import json
import math

import pytest
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src import config
from src.agents import goal_tools, nodes
from src.schemas import GoalPlanInput
from src.agents.state import AgentTask, OrchestratorDecision


def _calculate(**kwargs):
    return json.loads(goal_tools.calculate_goal_plan.invoke(kwargs))


def _call(name, args, call_id):
    return {"name": name, "args": args, "id": call_id}


def _submission(summary, charts=None, outcome="plan"):
    return {
        "output_type": "text" if not charts else "charts",
        "summary": summary,
        "charts": charts or [],
        "outcome": outcome,
    }


def test_goal_model_passes_zero_temperature_and_tools(monkeypatch):
    calls = []

    def fake_generate(_self, _messages, stop=None, run_manager=None, **kwargs):
        calls.append(kwargs)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Answer."))])

    monkeypatch.setattr(type(config.llm), "_generate", fake_generate)
    nodes.goal_llm.invoke([HumanMessage(content="Plan a goal.")])

    assert calls[0]["temperature"] == 0
    assert {tool["function"]["name"] for tool in calls[0]["tools"]} == {
        "calculate_goal_plan", "submit_goal_analysis",
    }


@pytest.mark.parametrize(
    ("saving_mode", "amounts", "expected"),
    [
        ("lump_sum", {"lump_sum_amount": 12000}, 12000),
        ("fixed_monthly", {"monthly_amount": 1000}, 12000),
        ("step_up_monthly", {"monthly_amount": 1000, "step_up_pct": 10}, 12000),
        ("combined", {"monthly_amount": 1000, "existing_savings": 5000}, 17000),
    ],
)
def test_starter_modes_at_zero_return(saving_mode, amounts, expected):
    result = _calculate(
        start_mode="starter_first", saving_mode=saving_mode,
        years=1, expected_return_pct=0, inflation_pct=0, **amounts,
    )
    assert result["status"] == "ok"
    assert result["future_value"] == expected
    assert result["real_worth_today"] == expected


def test_fixed_monthly_compounding_and_yearly_step_up():
    result = _calculate(
        monthly_amount=5000, years=2, expected_return_pct=12,
        saving_mode="step_up_monthly", step_up_pct=10,
    )
    monthly_rate = (1.12 ** (1 / 12)) - 1
    expected_fixed = 5000 * ((1 + monthly_rate) ** 24 - 1) / monthly_rate
    expected_step = sum(
        (5000 if month < 12 else 5500) * (1 + monthly_rate) ** (23 - month)
        for month in range(24)
    )
    assert result["fixed_future_value"] == pytest.approx(expected_fixed, abs=0.01)
    assert result["step_up_future_value"] == pytest.approx(expected_step, abs=0.01)
    assert result["future_value"] == result["step_up_future_value"]
    assert len(result["charts"]) == 2


def test_goal_first_education_inflates_target_and_solves_required_saving():
    result = _calculate(
        target_amount_today=2000000, years=8, goal_type="education",
        expected_return_pct=0, step_up_pct=10,
    )
    target = 2000000 * 1.1 ** 8
    assert result["inflation_pct"] == config.GOAL_EDUCATION_INFLATION_PCT
    assert result["future_target"] == pytest.approx(target, abs=0.01)
    assert result["fixed_monthly_required"] == pytest.approx(target / 96, abs=0.01)
    assert result["step_up_monthly_required"] < result["fixed_monthly_required"]
    assert result["future_value"] == pytest.approx(target, abs=0.01)


@pytest.mark.parametrize(
    ("messages", "expected_inflation"),
    [
        ([HumanMessage(content="Plan my retirement savings.")], config.GOAL_DEFAULT_INFLATION_PCT),
        ([HumanMessage(content="Plan for college tuition.")], config.GOAL_EDUCATION_INFLATION_PCT),
        ([], config.GOAL_EDUCATION_INFLATION_PCT),
        ([HumanMessage(content="College goal"), HumanMessage(content="Plan retirement.")], config.GOAL_DEFAULT_INFLATION_PCT),
    ],
)
def test_goal_type_matches_current_human_turn(messages, expected_inflation):
    call = AIMessage(content="", tool_calls=[_call(
        "calculate_goal_plan",
        {"goal_type": "education", "monthly_amount": 5000, "years": 10, "risk_comfort": "Moderate"},
        "calc",
    )])
    result = json.loads(nodes.goal_tools_node({"messages": [*messages, call]})["messages"][0].content)
    assert result["status"] == "ok"
    assert result["inflation_pct"] == expected_inflation


@pytest.mark.parametrize(
    ("summary", "expected"),
    [
        ("Estimated value: 12000. " + config.EDUCATIONAL_DISCLAIMER, " (Assumes 6.0% annual inflation.)"),
        ("The assumption is 6% inflation. " + config.EDUCATIONAL_DISCLAIMER, None),
        ("Estimated value: 12000.", " (Assumes 6.0% annual inflation.)"),
    ],
)
def test_goal_plan_summary_includes_verified_inflation(monkeypatch, summary, expected):
    calc = _calculate(monthly_amount=500, years=2, expected_return_pct=0)

    class Worker:
        def invoke(self, inputs, config):
            return {"messages": [
                *inputs["messages"],
                AIMessage(content="", tool_calls=[_call("calculate_goal_plan", {}, "calc")]),
                ToolMessage(content=json.dumps(calc), tool_call_id="calc"),
                AIMessage(content="", tool_calls=[_call(
                    "submit_goal_analysis", _submission(summary), "submit",
                )]),
                ToolMessage(content=json.dumps({
                    "status": "submitted", "output_type": "text", "summary": summary,
                    "charts": [], "active_goal": calc["active_goal"],
                }), tool_call_id="submit"),
            ]}

    monkeypatch.setattr(nodes, "goal_worker", Worker())
    output = nodes.goal_agent({"user_query": "Plan my savings", "task_description": "Plan."})
    result = output.update["agent_results"][0]["structured_output"]["summary"]
    if expected is None:
        assert result == summary
    else:
        assert expected in result
        if config.EDUCATIONAL_DISCLAIMER in summary:
            assert result.index(expected) < result.index(config.EDUCATIONAL_DISCLAIMER)


def test_goal_chart_omits_matching_cost_but_keeps_distinct_cost():
    matching = _calculate(
        target_amount_today=100000, years=2, expected_return_pct=0, inflation_pct=6,
    )
    assert [point["label"] for point in matching["charts"][0]["data"]] == [
        "Future amount", "Value in today's prices",
    ]
    shortfall = _calculate(
        target_amount_today=100000, years=2, monthly_budget=1000,
        expected_return_pct=0, inflation_pct=6,
    )
    assert shortfall["charts"][0]["data"][-1]["label"] == "Future goal cost"


def test_goal_first_lump_sum_reports_required_initial_amount():
    result = _calculate(
        start_mode="goal_first", saving_mode="lump_sum", target_amount_today=100000,
        years=2, expected_return_pct=10, inflation_pct=0, existing_savings=10000,
    )
    assert result["lump_sum_required"] == pytest.approx(100000 / 1.1**2 - 10000, abs=0.01)


def test_shortfall_levers_are_sufficient_when_available():
    result = _calculate(
        target_amount_today=100000, years=2, monthly_budget=1000,
        expected_return_pct=10, inflation_pct=0,
    )
    assert result["shortfall"] > 0
    extra = result["shortfall_levers"]["extra_years"]
    step = result["shortfall_levers"]["step_up_pct"]
    assert goal_tools._future_value(0, 1000, 2 + extra, 10) >= 100000
    assert goal_tools._future_value(0, 1000, 2, 10, step) == pytest.approx(100000, abs=2)


def test_shortfall_with_zero_budget_does_not_invent_step_up():
    result = _calculate(
        target_amount_today=100000, years=2, monthly_budget=0,
        expected_return_pct=0, inflation_pct=0,
    )
    assert result["shortfall_levers"] == {"extra_years": None, "step_up_pct": None}


@pytest.mark.parametrize(
    ("inputs", "fields"),
    [
        ({}, {"amount_or_target", "years", "risk_comfort_or_expected_return_pct"}),
        ({"monthly_amount": 5000, "risk_comfort": "Moderate"}, {"years"}),
        ({"start_mode": "goal_first", "years": 3, "risk_comfort": "Moderate"}, {"target_amount_today"}),
        ({"saving_mode": "step_up_monthly", "monthly_amount": 500, "years": 3, "risk_comfort": "Moderate"}, {"step_up_pct"}),
        ({"monthly_amount": 500, "years": 3, "risk_comfort": "Moderate", "include_portfolio_value": True}, {"portfolio_id"}),
    ],
)
def test_missing_goal_inputs_are_requested(inputs, fields):
    result = _calculate(**inputs)
    assert result["status"] == "needs_input"
    assert set(result["missing_fields"]) == fields


def test_risk_caution_checks_short_deadline_and_expected_return():
    result = _calculate(
        monthly_amount=1000, years=2, risk_comfort="Conservative", expected_return_pct=12,
    )
    assert result["timeline_risk_flagged"] is True
    assert "losses" in result["timeline_risk_note"]
    assert _calculate(monthly_amount=1000, years=5, risk_comfort="Aggressive")["timeline_risk_flagged"] is False


def test_portfolio_value_is_read_only_when_requested(monkeypatch):
    calls = []

    def holdings(portfolio_id):
        calls.append(portfolio_id)
        return [{"current_value": 3000}, {"current_value": 2000}]

    monkeypatch.setattr(goal_tools, "get_holdings", holdings)
    base = dict(monthly_amount=1000, years=1, expected_return_pct=0, existing_savings=2000)
    without = _calculate(**base, portfolio_id="p")
    assert calls == []
    with_portfolio = _calculate(**base, portfolio_id="p", include_portfolio_value=True)
    assert calls == ["p"]
    assert with_portfolio["future_value"] - without["future_value"] == 5000


def test_goal_input_rejects_nonfinite_and_negative_amounts():
    with pytest.raises(ValueError):
        GoalPlanInput(monthly_amount=math.nan)
    with pytest.raises(ValueError):
        GoalPlanInput(target_amount_today=-1)


def test_code_gate_rejects_unverified_summary_and_chart_numbers():
    calc = _calculate(monthly_amount=1000, years=2, expected_return_pct=0)
    base = [
        HumanMessage(content="Plan my savings."),
        AIMessage(content="", tool_calls=[_call("calculate_goal_plan", {}, "calc")]),
        ToolMessage(content=json.dumps(calc), tool_call_id="calc"),
    ]
    bad = AIMessage(content="", tool_calls=[
        _call("submit_goal_analysis", _submission("Your goal reaches 999999."), "bad"),
    ])
    rejected = nodes.goal_tools_node({"messages": [*base, bad]})["messages"][0]
    assert json.loads(rejected.content)["status"] == "error"
    assert "999999" in json.loads(rejected.content)["error"]

    chart = dict(calc["charts"][0])
    chart["data"] = [{"label": "Value", "value": 999999}]
    bad_chart = AIMessage(content="", tool_calls=[
        _call("submit_goal_analysis", _submission("A projection.", [chart]), "bad-chart"),
    ])
    assert json.loads(nodes.goal_tools_node({"messages": [*base, bad_chart]})["messages"][0].content)["status"] == "error"

    good = AIMessage(content="", tool_calls=[
        _call("submit_goal_analysis", _submission("Your goal reaches 24000.", calc["charts"]), "good"),
    ])
    accepted = json.loads(nodes.goal_tools_node({"messages": [*base, good]})["messages"][0].content)
    assert accepted["status"] == "submitted"
    assert accepted["active_goal"] == calc["active_goal"]


def test_code_gate_ignores_numbers_in_chart_text():
    calc = _calculate(monthly_amount=1000, years=2, expected_return_pct=0)
    chart = {
        **calc["charts"][0],
        "title": "Plan 2035",
        "caption": "Projection for 2035",
        "threshold_label": "Limit 2035",
        "data": [{"label": "Year 2035", "value": calc["future_value"]}],
    }
    messages = [
        HumanMessage(content="Plan my savings."),
        AIMessage(content="", tool_calls=[_call("calculate_goal_plan", {}, "calc")]),
        ToolMessage(content=json.dumps(calc), tool_call_id="calc"),
        AIMessage(content="", tool_calls=[_call(
            "submit_goal_analysis", _submission("A projection.", [chart]), "submit",
        )]),
    ]
    result = json.loads(nodes.goal_tools_node({"messages": messages})["messages"][0].content)
    assert result["status"] == "submitted"
    assert result["charts"][0]["data"][0]["value"] == calc["future_value"]


def test_repeated_numeric_gate_errors_return_verified_fallback(monkeypatch):
    class Model:
        def __init__(self):
            self.calls = 0

        def invoke(self, _messages):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(content="", tool_calls=[_call(
                    "calculate_goal_plan",
                    {"monthly_amount": 500, "years": 2, "expected_return_pct": 0},
                    "calc",
                )])
            return AIMessage(content="", tool_calls=[_call(
                "submit_goal_analysis",
                _submission("The amount is 999999."),
                f"submit-{self.calls}",
            )])

    model = Model()
    monkeypatch.setattr(nodes, "goal_llm", model)
    command = nodes.goal_agent({
        "user_query": "Plan my savings.", "task_description": "Plan.", "qa_messages": [],
    })
    output = command.update["agent_results"][0]["structured_output"]
    assert model.calls == 1 + config.GOAL_NUMERIC_GATE_MAX_RETRIES
    assert "₹12,000.00" in output["summary"]
    assert output["summary"].endswith(config.EDUCATIONAL_DISCLAIMER)
    assert output["charts"][0]["data"][0]["value"] == 12000
    assert output["active_goal"]["years"] == 2


def test_plain_text_product_refusal_preserves_active_goal(monkeypatch):
    class Model:
        def invoke(self, _messages):
            return AIMessage(content=(
                "I cannot recommend specific mutual funds, stocks, or investment products. "
                "I can help with other questions."
            ))

    monkeypatch.setattr(nodes, "goal_llm", Model())
    command = nodes.goal_agent({
        "user_query": "Which fund should I buy?", "task_description": "Respond.",
        "user_profile": {"active_goal": {"years": 10}},
    })
    output = command.update["agent_results"][0]["structured_output"]
    assert output["summary"].startswith(
        "I cannot recommend specific mutual funds, stocks, or investment products."
    )
    assert output["summary"].endswith(config.EDUCATIONAL_DISCLAIMER)
    assert output["active_goal"] is None


@pytest.mark.parametrize("missing", [None, ["years"], ["amount_or_target", "years", "risk_comfort_or_expected_return_pct"]])
def test_missing_goal_details_produce_friendly_question(monkeypatch, missing):
    class Worker:
        def invoke(self, inputs, config):
            messages = list(inputs["messages"])
            if missing is not None:
                messages.extend([
                    AIMessage(content="", tool_calls=[_call("calculate_goal_plan", {}, "calc")]),
                    ToolMessage(content=json.dumps({"status": "needs_input", "missing_fields": missing}), tool_call_id="calc"),
                ])
            messages.append(AIMessage(content="Please provide details."))
            return {"messages": messages}

    monkeypatch.setattr(nodes, "goal_worker", Worker())
    output = nodes.goal_agent({
        "user_query": "Help me plan a savings goal.", "task_description": "Help.",
    }).update["agent_results"][0]["structured_output"]
    assert output["output_type"] == "text"
    assert output["charts"] == [] and output["active_goal"] is None
    assert "time horizon in years" in output["summary"]
    assert "couldn't complete" not in output["summary"]
    assert output["summary"].endswith(config.EDUCATIONAL_DISCLAIMER)
    if missing == ["years"]:
        assert "risk comfort" not in output["summary"]
        assert "amount" not in output["summary"]
    else:
        assert "amount" in output["summary"] and "risk comfort" in output["summary"]


def test_goal_budget_enforced_within_batch_and_submission_allowed():
    args = {"monthly_amount": 500, "years": 2, "expected_return_pct": 0}
    calls = [
        _call("calculate_goal_plan", args, f"calc-{index}")
        for index in range(config.GOAL_MAX_TOOL_CALLS + 1)
    ]
    calls.append(_call("submit_goal_analysis", _submission("The future amount is 12000."), "submit"))
    results = nodes.goal_tools_node({"messages": [
        HumanMessage(content="Plan."),
        AIMessage(content="", tool_calls=calls),
    ]})["messages"]
    assert all(json.loads(result.content)["status"] == "ok" for result in results[:config.GOAL_MAX_TOOL_CALLS])
    assert json.loads(results[-2].content)["status"] == "error"
    assert "budget" in json.loads(results[-2].content)["error"]
    assert json.loads(results[-1].content)["status"] == "submitted"


def test_needs_input_or_refusal_does_not_set_active_goal():
    missing = _calculate(monthly_amount=500)
    messages = [
        HumanMessage(content="Plan."),
        AIMessage(content="", tool_calls=[_call("calculate_goal_plan", {}, "calc")]),
        ToolMessage(content=json.dumps(missing), tool_call_id="calc"),
        AIMessage(content="", tool_calls=[_call("submit_goal_analysis", _submission("What is your time horizon?", outcome="needs_input"), "submit")]),
    ]
    result = json.loads(nodes.goal_tools_node({"messages": messages})["messages"][0].content)
    assert result["status"] == "submitted"
    assert result["active_goal"] is None


def test_refusal_after_calculation_does_not_replace_active_goal():
    calc = _calculate(monthly_amount=500, years=2, expected_return_pct=0)
    messages = [
        HumanMessage(content="Plan."),
        AIMessage(content="", tool_calls=[_call("calculate_goal_plan", {}, "calc")]),
        ToolMessage(content=json.dumps(calc), tool_call_id="calc"),
        AIMessage(content="", tool_calls=[_call(
            "submit_goal_analysis",
            _submission("I cannot recommend a specific fund.", outcome="refusal"),
            "submit",
        )]),
    ]
    result = json.loads(nodes.goal_tools_node({"messages": messages})["messages"][0].content)
    assert result["status"] == "submitted"
    assert result["active_goal"] is None


def test_goal_trace_keeps_three_turns(monkeypatch):
    class Worker:
        def invoke(self, inputs, config):
            return {"messages": [
                *inputs["messages"],
                AIMessage(content="", tool_calls=[_call(
                    "submit_goal_analysis", _submission("Please provide a goal.", outcome="needs_input"), "submit",
                )]),
                ToolMessage(
                    content=json.dumps({
                        "status": "submitted", "output_type": "text",
                        "summary": "Please provide a goal.", "charts": [], "active_goal": None,
                    }),
                    tool_call_id="submit",
                ),
            ]}

    monkeypatch.setattr(nodes, "goal_worker", Worker())
    prior = [
        HumanMessage(content=f"old {index}", id=f"old-{index}")
        for index in range(config.GOAL_TRACE_MAX_MESSAGES)
    ]
    command = nodes.goal_agent({
        "user_query": "New goal", "task_description": "Help.", "qa_messages": [],
        "goal_messages": prior,
    })
    updates = command.update["goal_messages"]
    assert [message.id for message in updates if isinstance(message, RemoveMessage)] == ["old-0", "old-1"]
    assert len(prior) - 2 + sum(not isinstance(message, RemoveMessage) for message in updates) == config.GOAL_TRACE_MAX_MESSAGES
    assert "user_profile" not in command.update


def test_goal_route_saves_and_clears_compass_without_clearing_portfolio(monkeypatch):
    from src.agents import guardrails, main
    from src.agents.graph import finance_graph

    class Router:
        def invoke(self, _messages):
            return OrchestratorDecision(
                tasks=[AgentTask(agent_name="goal_agent", query="Plan my savings", task_description="Plan.")],
                requires_synthesis=False,
            )

    class Model:
        def __init__(self):
            self.responses = iter([
                AIMessage(content="", tool_calls=[_call(
                    "calculate_goal_plan",
                    {"monthly_amount": 500, "years": 2, "expected_return_pct": 0},
                    "calc",
                )]),
                AIMessage(content="", tool_calls=[_call(
                    "submit_goal_analysis",
                    _submission("The future amount is 12000. " + config.EDUCATIONAL_DISCLAIMER),
                    "submit",
                )]),
            ])

        def invoke(self, _messages):
            return next(self.responses)

    monkeypatch.setattr(nodes, "orchestrator_llm", Router())
    monkeypatch.setattr(nodes, "trim_messages", lambda messages, **_kwargs: list(messages))
    monkeypatch.setattr(nodes, "goal_llm", Model())
    guardrails.clear_response_cache()
    session = main.RAGSession()
    result = session.ask_with_charts("Plan my savings", portfolio_id="keep-portfolio")
    assert result["active_goal"]["years"] == 2
    state_config = {"configurable": {"thread_id": session.thread_id}}
    snapshot = finance_graph.get_state(state_config)
    assert snapshot.values["user_profile"]["active_goal"] == result["active_goal"]
    assert snapshot.values["portfolio_id"] == "keep-portfolio"
    session.clear_goal()
    cleared = finance_graph.get_state(state_config)
    assert "active_goal" not in cleared.values["user_profile"]
    assert cleared.values["goal_messages"] == []
    assert cleared.values["portfolio_id"] == "keep-portfolio"


def test_goal_agent_preserves_saved_goal_when_no_calculation_runs(monkeypatch):
    from types import SimpleNamespace

    from langchain_core.messages import AIMessage, HumanMessage

    from src.agents import nodes
    from src import config

    saved_goal = {"years": 10, "monthly_amount": 5000.0}
    monkeypatch.setattr(
        nodes,
        "goal_worker",
        SimpleNamespace(invoke=lambda *args, **kwargs: {
            "messages": [HumanMessage(content="goal"), AIMessage(content="Please provide details.")],
        }),
    )
    result = nodes.goal_agent({
        "user_query": "Help with my goal",
        "task_description": "Discuss the saved goal",
        "user_profile": {"active_goal": saved_goal},
    })
    output = result.update["agent_results"][0]["structured_output"]
    assert output["active_goal"] == saved_goal
    assert "10 years" in output["summary"]
    assert output["summary"].endswith(config.EDUCATIONAL_DISCLAIMER)
    assert output["output_type"] == "text"
    assert output["charts"] == []
