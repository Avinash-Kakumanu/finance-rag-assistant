import json

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage

from src.agents.nodes import finalize_portfolio_node


def _tool_iteration(tool_name, tool_call_id, payload):
    return [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": tool_name,
                    "args": {"portfolio_id": "portfolio-1"},
                    "id": tool_call_id,
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(
            content=json.dumps(payload),
            tool_call_id=tool_call_id,
        ),
    ]


def test_finalize_creates_compact_trace_results_and_trims_history():
    prior_messages = [
        (HumanMessage if index % 2 == 0 else AIMessage)(
            content=f"prior-{index}",
            id=f"prior-{index}",
        )
        for index in range(8)
    ]
    current_messages = [
        HumanMessage(content="Review portfolio concentration."),
        *_tool_iteration(
            "get_total_invested",
            "call-1",
            {"status": "ok", "total_invested": 10000},
        ),
        *_tool_iteration(
            "get_single_holding_weight",
            "call-2",
            {
                "status": "ok",
                "holdings": [
                    {"identifier": "FUND-A", "weight_pct": 35, "flagged": True}
                ],
            },
        ),
        *_tool_iteration(
            "get_sector_concentration",
            "call-3",
            {
                "status": "ok",
                "sectors": [{"sector": "Banking", "flagged": False}],
            },
        ),
        *_tool_iteration(
            "submit_portfolio_analysis",
            "submit-call",
            {
                "status": "submitted",
                "output_type": "mixed",
                "summary": (
                    "Portfolio summary. Disclaimer: This analysis is for "
                    "educational purposes only and is not investment advice."
                ),
                "charts": [
                    {
                        "chart_type": "bar",
                        "title": "Holding weights",
                        "unit": "pct",
                        "threshold_value": 20,
                        "threshold_label": "20%",
                        "data": [
                            {
                                "label": "FUND-A",
                                "value": 35,
                                "flagged": True,
                            }
                        ],
                        "caption": "Holding weights.",
                    }
                ],
            },
        ),
    ]

    update = finalize_portfolio_node(
        {
            "messages": current_messages,
            "portfolio_messages": prior_messages,
            "agent_results": [],
        }
    )

    portfolio_messages = update["portfolio_messages"]
    removals = [message for message in portfolio_messages if isinstance(message, RemoveMessage)]
    retained = [message for message in portfolio_messages if not isinstance(message, RemoveMessage)]
    assert [message.id for message in removals] == [
        "prior-0",
        "prior-1",
        "prior-2",
        "prior-3",
    ]
    assert len(prior_messages[4:]) + len(retained) == 6
    assert isinstance(retained[0], HumanMessage)
    assert retained[0].content == "Review portfolio concentration."
    assert isinstance(retained[1], AIMessage)

    trace_lines = retained[1].content.splitlines()
    assert len(trace_lines) == 4
    assert trace_lines[0].startswith("Initial Check: get_total_invested")
    assert "total_invested=10000" in trace_lines[0]
    assert trace_lines[1].startswith("Pivot: get_single_holding_weight")
    assert "FUND-A.flagged=True" in trace_lines[1]
    assert trace_lines[2].startswith("Drill-Down: get_sector_concentration")
    assert "Banking.flagged=False" in trace_lines[2]
    assert trace_lines[3].startswith("Unexplored Next Steps: ")

    assert [result["tool_name"] for result in update["agent_results"][:-1]] == [
        "get_total_invested",
        "get_single_holding_weight",
        "get_sector_concentration",
    ]
    submission = update["agent_results"][-1]
    assert submission["agent"] == "portfolio_agent"
    assert submission["structured_output"]["output_type"] == "mixed"
    assert submission["structured_output"]["summary"].startswith("Portfolio summary.")
    assert submission["structured_output"]["charts"][0]["data"][0]["flagged"] is True

    assert all(not isinstance(message, ToolMessage) for message in retained)
    assert all(
        not (isinstance(message, AIMessage) and message.tool_calls)
        for message in retained
    )


def test_finalize_marks_absent_pivot_and_drill_down():
    update = finalize_portfolio_node(
        {
            "messages": [
                HumanMessage(content="Summarize holdings."),
                AIMessage(content="Fallback summary."),
            ],
            "portfolio_messages": [],
        }
    )

    trace = update["portfolio_messages"][-1].content
    assert "Pivot: None (single-pass check)" in trace
    assert "Drill-Down: None" in trace
    assert update["agent_results"] == [
        {
            "agent": "portfolio_agent",
            "structured_output": {
                "output_type": "text",
                "summary": "Fallback summary.",
                "charts": [],
            },
        }
    ]
