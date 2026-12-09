import os

os.environ.setdefault("OPENAI_API_KEY", "test-key")

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from pydantic import ValidationError

from src import config
from src.agents import guardrails, main as main_module, nodes
from src.agents.state import ChartSpec, PortfolioAnalysisOutput


def _chart(
    *,
    chart_type: str = "bar",
    unit: str = "pct",
) -> dict:
    return {
        "chart_type": chart_type,
        "title": "Allocation",
        "unit": unit,
        "data": [{"label": "Equity", "value": 70}],
        "caption": "Portfolio allocation",
    }


def _kpi_messages(payload, *, call_id="kpi", tool_name="get_asset_allocation"):
    return [
        AIMessage(
            content="",
            tool_calls=[{"name": tool_name, "args": {}, "id": call_id}],
        ),
        ToolMessage(content=json.dumps(payload), tool_call_id=call_id),
    ]


def _submission_message(summary, charts=None, *, call_id="submit"):
    return AIMessage(
        content="",
        tool_calls=[{
            "name": "submit_portfolio_analysis",
            "args": {"output_type": "text", "summary": summary, "charts": charts or []},
            "id": call_id,
        }],
    )


def test_portfolio_agent_without_portfolio_id_skips_worker_and_llm(monkeypatch):
    class ForbiddenCall:
        def invoke(self, *_args, **_kwargs):
            raise AssertionError("Portfolio worker must not be invoked.")

    monkeypatch.setattr(nodes.portfolio_worker, "invoke", ForbiddenCall().invoke)
    monkeypatch.setattr(nodes, "portfolio_llm", ForbiddenCall())

    command = nodes.portfolio_agent(
        {
            "user_query": "Review my holdings.",
            "task_description": "Provide an educational portfolio review.",
        }
    )

    assert command.goto == "synthesizer"
    assert command.update["requires_synthesis"] is False
    assert command.update["agent_results"] == [
        {
            "agent_name": "portfolio_agent",
            "query": "Review my holdings.",
            "task_description": "Provide an educational portfolio review.",
            "answer": (
                "Please upload a portfolio statement (CSV or PDF) first "
                "so I can analyse your holdings."
            ),
        }
    ]


def test_portfolio_recursion_breaker_returns_error_and_compacts_trace(monkeypatch):
    class RecursionLimitWorker:
        def invoke(self, *_args, **_kwargs):
            raise GraphRecursionError("test recursion limit")

    monkeypatch.setattr(
        nodes.portfolio_worker,
        "invoke",
        RecursionLimitWorker().invoke,
    )
    prior_messages = [
        HumanMessage(content=f"Prior question {index}", id=f"prior-{index}")
        for index in range(config.PORTFOLIO_TRACE_MAX_MESSAGES + 2)
    ]

    command = nodes.portfolio_agent(
        {
            "user_query": "Summarize my portfolio.",
            "task_description": "Provide an educational summary.",
            "portfolio_id": "verified-portfolio",
            "portfolio_messages": prior_messages,
        }
    )

    error_result = next(
        result
        for result in command.update["agent_results"]
        if result.get("tool_name") == "portfolio_agent"
    )
    assert error_result["output"] == {
        "status": "error",
        "error": "Portfolio analysis stopped at the recursion limit.",
    }

    updates = command.update["portfolio_messages"]
    removed_ids = {message.id for message in updates if isinstance(message, RemoveMessage)}
    retained_updates = [
        message for message in updates if not isinstance(message, RemoveMessage)
    ]
    assert removed_ids == {"prior-0", "prior-1", "prior-2", "prior-3"}
    assert len(retained_updates) == 2
    assert len(prior_messages) - len(removed_ids) + len(retained_updates) == (
        config.PORTFOLIO_TRACE_MAX_MESSAGES
    )
    assert isinstance(retained_updates[-1], AIMessage)
    assert not retained_updates[-1].tool_calls


def test_portfolio_output_schema_limits_charts_and_chart_literals():
    valid_output = PortfolioAnalysisOutput.model_validate(
        {
            "output_type": "charts",
            "summary": "Allocation overview.",
            "charts": [_chart(), _chart(), _chart()],
        }
    )
    assert len(valid_output.charts) == 3

    with pytest.raises(ValidationError):
        PortfolioAnalysisOutput.model_validate(
            {
                "output_type": "charts",
                "summary": "Allocation overview.",
                "charts": [_chart() for _ in range(4)],
            }
        )

    for invalid_chart in (
        _chart(chart_type="pie"),
        _chart(unit="usd"),
    ):
        with pytest.raises(ValidationError):
            ChartSpec.model_validate(invalid_chart)


def test_portfolio_prompt_specifies_schema_filters_and_tool_budget():
    prompt = nodes.PORTFOLIO_PROMPT
    assert config.PORTFOLIO_PROMPT_VERSION == "portfolio-v6"
    assert (
        'The ONLY allowed chart_type values are "bar", "horizontal_bar", '
        '"grouped_bar", "donut", and "line". Never use "pie"'
    ) in prompt
    assert (
        'The ONLY valid asset_type_filters values are '
        '["Equity", "Mutual Fund", "FD", "Govt Security"]'
    ) in prompt
    assert 'ONLY in identifier_filters, never in asset_type_filters' in prompt
    assert 'never exceed 8 total KPI calls' in prompt
    assert 'without identifier_filters, once each' in prompt
    assert 'Use at most 7 KPI calls total, then immediately call submit_portfolio_analysis' in prompt
    assert 'call get_profile_alignment once, forwarding every provided horizon and risk_comfort value' in prompt
    assert 'A non-flagged horizon is not evidence that risk comfort aligns' in prompt
    assert 'explicitly report the returned equity weight, setting value, and threshold' in prompt
    assert 'Equity is [equity_weight_pct]%, above the [value] risk-comfort ceiling of [threshold_pct]%.' in prompt
    assert 'get_horizon_alignment' not in prompt
    assert 'get_risk_comfort_alignment' not in prompt
    assert 'Never include null entries in charts' in prompt
    assert 'Never invent figures or implied zeros' in prompt
    assert config.EDUCATIONAL_DISCLAIMER in prompt


@pytest.mark.parametrize("charts", [[None], [None, _chart(), None]])
def test_portfolio_submission_filters_null_charts_and_preserves_valid_charts(charts):
    args = {"output_type": "text", "summary": "Summary.", "charts": charts}
    message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "submit_portfolio_analysis",
                "args": args,
                "id": "submit",
                "type": "tool_call",
            }
        ],
    )

    result = nodes.portfolio_tools_node({
        "messages": [
            HumanMessage(content="Review."),
            *_kpi_messages({"weight_pct": 70}),
            message,
        ]
    })["messages"][0]
    payload = json.loads(result.content)
    validated = PortfolioAnalysisOutput.model_validate(payload)

    assert result.tool_call_id == "submit"
    assert payload["status"] == "submitted"
    assert [chart.model_dump(exclude_none=True) for chart in validated.charts] == [
        _chart() for chart in charts if chart is not None
    ]
    assert message.tool_calls[0]["args"]["charts"] == charts


def test_portfolio_kpi_budget_blocks_extra_calls_and_allows_submission(monkeypatch):
    class CountingTool:
        def __init__(self):
            self.calls = 0

        def invoke(self, _args):
            self.calls += 1
            return {"status": "ok", "weight_pct": 70}

    tool = CountingTool()
    monkeypatch.setitem(nodes.portfolio_tools_by_name, "get_asset_allocation", tool)
    previous_turn = [
        message
        for index in range(config.PORTFOLIO_MAX_TOOL_CALLS)
        for message in _kpi_messages({"weight_pct": 70}, call_id=f"old-{index}")
    ]
    current_turn = [
        message
        for index in range(config.PORTFOLIO_MAX_TOOL_CALLS - 1)
        for message in _kpi_messages({"weight_pct": 70}, call_id=f"current-{index}")
    ]
    calls = [
        {"name": "get_asset_allocation", "args": {}, "id": "allowed"},
        {"name": "get_asset_allocation", "args": {}, "id": "blocked"},
        {"name": "submit_portfolio_analysis", "args": {
            "output_type": "text", "summary": "Weight is 70%.", "charts": [],
        }, "id": "submit"},
    ]
    messages = [
        HumanMessage(content="Previous turn."), *previous_turn,
        HumanMessage(content="Current turn."), *current_turn,
        AIMessage(content="", tool_calls=calls),
    ]
    results = nodes.portfolio_tools_node({"messages": messages})["messages"]
    assert tool.calls == 1
    assert json.loads(results[0].content)["status"] == "ok"
    assert json.loads(results[1].content) == {
        "status": "error",
        "error": (
            f"KPI tool call budget ({config.PORTFOLIO_MAX_TOOL_CALLS}) reached for this turn. "
            "Call submit_portfolio_analysis now using gathered results."
        ),
    }
    assert json.loads(results[2].content)["status"] == "submitted"

    retry = AIMessage(content="", tool_calls=[
        {"name": "get_asset_allocation", "args": {}, "id": "retry"},
    ])
    retry_result = nodes.portfolio_tools_node({
        "messages": [*messages, *results, retry],
    })["messages"][0]
    assert json.loads(retry_result.content) == json.loads(results[1].content)
    assert tool.calls == 1

    reset_result = nodes.portfolio_tools_node({
        "messages": [*messages, *results, HumanMessage(content="Next turn."), retry],
    })["messages"][0]
    assert json.loads(reset_result.content)["status"] == "ok"
    assert tool.calls == 2


def test_portfolio_numeric_gate_accepts_exact_rounded_profile_and_reason_values():
    chart = _chart()
    chart["data"][0]["value"] = 49.02
    chart["threshold_value"] = 20
    chart["threshold_label"] = "20%"
    messages = [
        HumanMessage(content='Task: Review\nuser_profile: {"horizon": "5+ yrs"}'),
        *_kpi_messages({
            "weight_pct": 49.0196,
            "threshold_pct": 20,
            "cagr_pct": None,
            "reason": "Less than 365 days.",
        }),
        _submission_message(
            "Weight is 49.02%, precisely 49.0196%. Horizon: 5 years. "
            "Less than 365 days.",
            [None, chart],
        ),
    ]

    payload = json.loads(nodes.portfolio_tools_node({"messages": messages})["messages"][0].content)
    assert payload["status"] == "submitted"
    assert ChartSpec.model_validate(payload["charts"][0]).model_dump(exclude_none=True) == chart


def test_portfolio_numeric_gate_grounds_profile_check_threshold(monkeypatch):
    from src.agents import portfolio_tools

    monkeypatch.setattr(portfolio_tools, "get_holdings", lambda _portfolio_id: [{
        "asset_type": "Equity", "category_or_sector": "Banking", "current_value": 100,
    }])
    profile_result = json.loads(portfolio_tools.get_profile_alignment.invoke({
        "portfolio_id": "portfolio-1", "horizon": "5+ yrs", "risk_comfort": "Conservative",
    }))
    chart = _chart()
    chart["data"][0]["value"] = 100
    chart["threshold_value"] = 40
    messages = [
        HumanMessage(content='user_profile: {"horizon": "5+ yrs", "risk_comfort": "Conservative"}'),
        *_kpi_messages(profile_result, tool_name="get_profile_alignment"),
        _submission_message("Equity is 100%, above the conservative threshold of 40%.", [chart]),
    ]

    result = json.loads(nodes.portfolio_tools_node({"messages": messages})["messages"][0].content)
    assert result["status"] == "submitted"
    messages[-1] = _submission_message("The conservative threshold is 41%.")
    result = json.loads(nodes.portfolio_tools_node({"messages": messages})["messages"][0].content)
    assert result["status"] == "error"
    assert "41" in result["error"]


def test_portfolio_numeric_gate_rejects_overrounded_and_invented_chart_claims():
    chart = _chart()
    chart["data"][0]["value"] = 99
    chart["caption"] = "Compare with 88%."
    messages = [
        HumanMessage(content="Review."),
        *_kpi_messages({"weight_pct": 49.0196}),
        _submission_message("Weight is 49%.", [chart]),
    ]

    message = nodes.portfolio_tools_node({"messages": messages})["messages"][0]
    payload = json.loads(message.content)
    assert message.tool_call_id == "submit"
    assert payload["status"] == "error"
    assert all(value in payload["error"] for value in ("49", "99"))
    assert "88" not in payload["error"]


@pytest.mark.parametrize(
    ("summary", "status"),
    [
        ("Weight: 49%.", "error"),
        ("Weight: 49.0%.", "error"),
        ("Weight: 49.00%.", "submitted"),
        ("Weight: 49.004%.", "submitted"),
        ("Unverified: .5 and 1e2.", "error"),
    ],
)
def test_portfolio_numeric_gate_requires_two_places_for_rounded_summary(summary, status):
    messages = [
        HumanMessage(content="Review."),
        *_kpi_messages({"weight_pct": 49.004}),
        _submission_message(summary),
    ]

    payload = json.loads(nodes.portfolio_tools_node({"messages": messages})["messages"][0].content)
    assert payload["status"] == status


def test_portfolio_numeric_gate_excludes_prior_turn_submissions_and_failed_tools():
    messages = [
        HumanMessage(content='user_profile: {"horizon": "7 years"}'),
        *_kpi_messages({"weight_pct": 77}, call_id="old"),
        HumanMessage(content='user_profile: {"horizon": "5+ yrs"}'),
        *_kpi_messages({"status": "error", "value": 44}, call_id="failed"),
        *_kpi_messages({"status": "submitted", "value": 66}, call_id="earlier-submit",
                       tool_name="submit_portfolio_analysis"),
        _submission_message("Values are 77, 7, 44 and 66."),
    ]

    payload = json.loads(nodes.portfolio_tools_node({"messages": messages})["messages"][0].content)
    assert payload["status"] == "error"
    assert all(value in payload["error"] for value in ("77", "7", "44", "66"))


def test_portfolio_numeric_gate_is_not_enforced_without_kpi_results():
    human = HumanMessage(content="Can you advise on crypto?")
    refusal = _submission_message("I cannot advise on crypto.")
    invented = _submission_message("The return is 12%.")

    assert json.loads(nodes.portfolio_tools_node(
        {"messages": [human, refusal]}
    )["messages"][0].content)["status"] == "submitted"
    assert json.loads(nodes.portfolio_tools_node(
        {"messages": [human, invented]}
    )["messages"][0].content)["status"] == "submitted"
    assert json.loads(nodes.portfolio_tools_node({
        "messages": [
            HumanMessage(content="Earlier review."),
            *_kpi_messages({"weight_pct": 49}),
            human,
            invented,
        ]
    })["messages"][0].content)["status"] == "submitted"


def test_portfolio_numeric_gate_checks_chart_values_not_chart_text():
    chart = _chart()
    chart.update({
        "title": "Allocation in 2026",
        "caption": "Compared with 99 last year.",
        "threshold_value": "20",
        "threshold_label": "Limit 999%",
    })
    chart["data"] = [{"label": "Fund 2025", "value": "49.02", "series": "2024"}]
    messages = [
        HumanMessage(content="Review."),
        *_kpi_messages({"weight_pct": 49.0196, "threshold_pct": 20}),
        _submission_message("Weight is 49.02%.", [chart]),
    ]

    payload = json.loads(nodes.portfolio_tools_node({"messages": messages})["messages"][0].content)
    assert payload["status"] == "submitted"
    assert payload["charts"][0]["data"][0]["value"] == 49.02

    chart["threshold_value"] = 21
    payload = json.loads(nodes.portfolio_tools_node({"messages": messages})["messages"][0].content)
    assert payload["status"] == "error"
    assert "21" in payload["error"]
    assert "2026" not in payload["error"]


def test_portfolio_numeric_gate_allows_only_two_errors_per_turn(caplog):
    human = HumanMessage(content="Review.")
    kpi_messages = _kpi_messages({"weight_pct": 49.0196})
    first = _submission_message("Weight: 49%.", call_id="first")
    first_result = nodes.portfolio_tools_node({
        "messages": [human, *kpi_messages, first]
    })["messages"][0]
    assert json.loads(first_result.content)["status"] == "error"

    retry = _submission_message("Weight: 99%.", call_id="retry")
    retry_result = nodes.portfolio_tools_node({
        "messages": [human, *kpi_messages, first, first_result, retry]
    })["messages"][0]
    assert json.loads(retry_result.content)["status"] == "error"

    final_retry = _submission_message("Weight: 98%.", call_id="final-retry")
    final_result = nodes.portfolio_tools_node({
        "messages": [
            human, *kpi_messages, first, first_result, retry, retry_result, final_retry
        ]
    })["messages"][0]
    assert json.loads(final_result.content)["status"] == "submitted"
    assert "numeric gate retry limit reached" in caplog.text

    new_turn = [
        human, *kpi_messages, first, first_result, retry, retry_result,
        final_retry, final_result,
        HumanMessage(content="Review again."),
        *_kpi_messages({"weight_pct": 49.0196}, call_id="new-kpi"),
        _submission_message("Weight: 99%.", call_id="new-submit"),
    ]
    assert json.loads(nodes.portfolio_tools_node({
        "messages": new_turn
    })["messages"][0].content)["status"] == "error"


def test_portfolio_numeric_gate_retry_cap_counts_submission_errors_not_kpi_errors():
    human = HumanMessage(content="Review.")
    failed_kpi = _kpi_messages({"status": "error", "value": 44})
    bad_schema = _submission_message("Summary.", [_chart(chart_type="pie")], call_id="invalid")
    schema_error = nodes.portfolio_tools_node({
        "messages": [human, *failed_kpi, bad_schema]
    })["messages"][0]
    assert json.loads(schema_error.content)["status"] == "error"

    retry = _submission_message("Weight: 99%.", call_id="retry")
    assert json.loads(nodes.portfolio_tools_node({
        "messages": [human, *failed_kpi, retry]
    })["messages"][0].content)["status"] == "error"
    retry_error = nodes.portfolio_tools_node({
        "messages": [human, *failed_kpi, bad_schema, schema_error, retry]
    })["messages"][0]
    assert json.loads(retry_error.content)["status"] == "error"

    final_retry = _submission_message("Weight: 98%.", call_id="final-retry")
    assert json.loads(nodes.portfolio_tools_node({
        "messages": [
            human, *failed_kpi, bad_schema, schema_error, retry, retry_error, final_retry
        ]
    })["messages"][0].content)["status"] == "submitted"


def test_portfolio_numeric_gate_applies_retry_cap_within_a_tool_batch():
    first = _submission_message("Weight: 49%.", call_id="first")
    second = _submission_message("Weight: 99%.", call_id="second")
    third = _submission_message("Weight: 98%.", call_id="third")
    batch = AIMessage(
        content="", tool_calls=[*first.tool_calls, *second.tool_calls, *third.tool_calls]
    )
    results = nodes.portfolio_tools_node({
        "messages": [
            HumanMessage(content="Review."),
            *_kpi_messages({"weight_pct": 49.0196}),
            batch,
        ]
    })["messages"]
    assert [json.loads(result.content)["status"] for result in results] == [
        "error", "error", "submitted"
    ]


def test_portfolio_graph_finishes_after_two_numeric_retries(monkeypatch):
    class KpiTool:
        def invoke(self, _args):
            return {"status": "ok", "weight_pct": 49.0196}

    class Model:
        def __init__(self):
            self.responses = iter([
                AIMessage(content="", tool_calls=[{
                    "name": "get_asset_allocation", "args": {}, "id": "kpi"
                }]),
                _submission_message("Weight: 49%.", call_id="first"),
                _submission_message("Weight: 99%.", call_id="retry"),
                _submission_message("Weight: 98%.", call_id="final-retry"),
                AIMessage(content="Done."),
            ])

        def invoke(self, _messages):
            return next(self.responses)

    monkeypatch.setitem(nodes.portfolio_tools_by_name, "get_asset_allocation", KpiTool())
    monkeypatch.setattr(nodes, "portfolio_llm", Model())
    result = nodes.portfolio_worker.invoke(
        {
            "messages": [HumanMessage(content="Review.")],
            "portfolio_messages": [],
            "agent_results": [],
        },
        config={"recursion_limit": config.PORTFOLIO_RECURSION_LIMIT},
    )

    submission_results = [
        json.loads(message.content)
        for message in result["messages"]
        if isinstance(message, ToolMessage)
        and message.tool_call_id in {"first", "retry", "final-retry"}
    ]
    assert [payload["status"] for payload in submission_results] == [
        "error", "error", "submitted"
    ]
    assert result["agent_results"][-1]["structured_output"]["summary"] == "Weight: 98%."


def test_portfolio_numeric_gate_ignores_nulls_booleans_and_list_lengths():
    messages = [
        HumanMessage(content="Review."),
        *_kpi_messages({"metric": None, "flagged": False, "holdings": [{}, {}]}),
        _submission_message("Metrics are 0 and 2."),
    ]

    payload = json.loads(nodes.portfolio_tools_node({"messages": messages})["messages"][0].content)
    assert payload["status"] == "error"
    assert "0" in payload["error"] and "2" in payload["error"]


def test_portfolio_numeric_gate_parses_indian_digit_grouping():
    messages = [
        HumanMessage(content="Review."),
        *_kpi_messages({"current_value": 123456.78}),
        _submission_message("Current value is ₹1,23,456.78."),
    ]

    payload = json.loads(nodes.portfolio_tools_node({"messages": messages})["messages"][0].content)
    assert payload["status"] == "submitted"


def test_portfolio_numeric_gate_accepts_prior_batch_kpi_and_corrected_submission(monkeypatch):
    class KpiTool:
        def invoke(self, _args):
            return {"status": "ok", "weight_pct": 49.0196}

    monkeypatch.setitem(nodes.portfolio_tools_by_name, "get_asset_allocation", KpiTool())
    human = HumanMessage(content="Review.")
    batch = AIMessage(content="", tool_calls=[
        {"name": "get_asset_allocation", "args": {}, "id": "kpi"},
        {"name": "submit_portfolio_analysis",
         "args": {"output_type": "text", "summary": "Weight: 49%.", "charts": []},
         "id": "first-submit"},
    ])
    results = nodes.portfolio_tools_node({"messages": [human, batch]})["messages"]
    assert [json.loads(message.content)["status"] for message in results] == ["ok", "error"]

    valid_batch = batch.model_copy(deep=True)
    valid_batch.tool_calls[1]["args"]["summary"] = "Weight: 49.02%."
    valid_results = nodes.portfolio_tools_node({"messages": [human, valid_batch]})["messages"]
    assert json.loads(valid_results[1].content)["status"] == "submitted"

    correction = _submission_message("Weight: 49.02%.", call_id="retry")
    corrected = nodes.portfolio_tools_node({
        "messages": [human, batch, *results, correction]
    })["messages"][0]
    assert json.loads(corrected.content)["status"] == "submitted"
    final = nodes.finalize_portfolio_node({
        "messages": [human, batch, *results, correction, corrected],
        "portfolio_messages": [],
    })
    assert final["agent_results"][-1]["structured_output"]["summary"] == "Weight: 49.02%."

    with pytest.raises(ValueError, match="failed validation and was not corrected"):
        nodes.finalize_portfolio_node({
            "messages": [human, batch, *results, AIMessage(content="Weight: 49%.")],
            "portfolio_messages": [],
        })


def test_portfolio_submission_still_rejects_invalid_non_null_charts():
    result = nodes.portfolio_tools_node(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "submit_portfolio_analysis",
                            "args": {
                                "output_type": "charts",
                                "summary": "Summary.",
                                "charts": [None, _chart(chart_type="pie")],
                            },
                            "id": "invalid-chart",
                        }
                    ],
                )
            ]
        }
    )["messages"][0]

    assert json.loads(result.content)["status"] == "error"


def test_portfolio_tools_node_isolates_invalid_calls_and_tool_exceptions(monkeypatch):
    invalid_result = nodes.portfolio_tools_node(
        {
            "messages": [
                AIMessage(
                    content="",
                    invalid_tool_calls=[
                        {
                            "name": "get_total_invested",
                            "args": "not-json",
                            "id": "invalid-kpi-call",
                            "error": "Malformed arguments.",
                            "type": "invalid_tool_call",
                        }
                    ],
                )
            ]
        }
    )
    invalid_message = invalid_result["messages"][0]
    assert invalid_message.tool_call_id == "invalid-kpi-call"
    assert json.loads(invalid_message.content) == {
        "status": "error",
        "error": "Malformed arguments.",
    }

    class FailingTool:
        def invoke(self, _args):
            raise RuntimeError("KPI unavailable")

    monkeypatch.setitem(
        nodes.portfolio_tools_by_name,
        "get_total_invested",
        FailingTool(),
    )
    exception_result = nodes.portfolio_tools_node(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "get_total_invested",
                            "args": {"portfolio_id": "verified-portfolio"},
                            "id": "failing-kpi-call",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        }
    )
    exception_message = exception_result["messages"][0]
    assert exception_message.tool_call_id == "failing-kpi-call"
    assert json.loads(exception_message.content) == {
        "status": "error",
        "error": "KPI unavailable",
    }


def test_portfolio_response_contains_educational_disclaimer(monkeypatch):
    class PortfolioResultGraph:
        def invoke(self, _state, config=None):
            return {
                "final_answer": "Your portfolio analysis is ready.",
                "agent_results": [
                    {
                        "agent": "portfolio_agent",
                        "structured_output": {
                            "output_type": "text",
                            "summary": "Your portfolio analysis is ready.",
                            "charts": [],
                        },
                    }
                ],
            }

    monkeypatch.setattr(main_module, "finance_graph", PortfolioResultGraph())
    guardrails.clear_response_cache()
    try:
        response = main_module.RAGSession().ask_with_charts(
            "Summarize my portfolio.",
            portfolio_id="verified-portfolio",
        )
    finally:
        guardrails.clear_response_cache()

    assert response["final_answer"].endswith(config.EDUCATIONAL_DISCLAIMER)


@pytest.mark.parametrize("chart_type", ["bar", "horizontal_bar", "grouped_bar", "donut", "line"])
def test_chart_renderer_preserves_values_and_formats_units(monkeypatch, chart_type):
    from src.ui import charts as renderer

    figures, captions = [], []
    monkeypatch.setattr(renderer.st, "plotly_chart", lambda figure, **kwargs: figures.append(figure))
    monkeypatch.setattr(renderer.st, "caption", captions.append)
    chart = {
        "chart_type": chart_type, "unit": "pct", "title": "Allocation",
        "data": [
            {"label": "Equity", "value": 70, "series": "Actual", "flagged": True},
            {"label": "Debt", "value": 30, "series": "Target"},
        ],
        "caption": "Allocation breakdown", "threshold_value": 50,
    }
    renderer.render_charts([chart])
    assert len(figures) == 1 and captions == ["Allocation breakdown"]
    assert sum(len(trace["values"] if chart_type == "donut" else trace["x"]) for trace in figures[0].to_plotly_json()["data"]) >= 2
    assert len(figures[0].layout.shapes) == (0 if chart_type == "donut" else 1)


def test_chart_renderer_rejects_unknown_units_and_chart_types(monkeypatch):
    from src.ui import charts as renderer

    monkeypatch.setattr(renderer.st, "plotly_chart", lambda *_args, **_kwargs: None)
    with pytest.raises(ValueError, match="Unsupported chart unit"):
        renderer.render_charts([_chart(unit="unknown")])
    with pytest.raises(ValueError, match="Unsupported chart type"):
        renderer.render_charts([_chart(chart_type="unknown")])
