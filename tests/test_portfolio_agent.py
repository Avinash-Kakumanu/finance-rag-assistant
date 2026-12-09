import os

os.environ.setdefault("OPENAI_API_KEY", "test-key")

import csv
import json

from langchain_core.messages import AIMessage

from src.agents import nodes
from src.agents.portfolio_extraction import get_holdings, ingest_portfolio_csv


def _create_portfolio(tmp_path):
    row = {
        "asset_type": "Equity",
        "identifier": "BANK-A",
        "category_or_sector": "Banking",
        "units": "10",
        "buy_price_or_rate": "100",
        "buy_date": "2024-01-01",
        "current_value": "5000",
    }
    csv_path = tmp_path / "holdings.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    return ingest_portfolio_csv(csv_path)


class FakePortfolioModel:
    def __init__(self, portfolio_id):
        self.portfolio_id = portfolio_id
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        if len(self.calls) == 1:
            human_content = str(messages[-1].content)
            assert f"portfolio_id: {self.portfolio_id}" in human_content
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_total_invested",
                        "args": {"portfolio_id": self.portfolio_id},
                        "id": "portfolio-call-1",
                        "type": "tool_call",
                    },
                    {
                        "name": "get_single_holding_weight",
                        "args": {
                            "portfolio_id": self.portfolio_id,
                            "concentration_threshold_pct": 20,
                        },
                        "id": "portfolio-call-2",
                        "type": "tool_call",
                    },
                ],
            )
        return AIMessage(content="Portfolio observations are ready.")


def test_portfolio_agent_runs_tools_finalizer_and_returns_trace(
    tmp_path,
    monkeypatch,
):
    portfolio_id = _create_portfolio(tmp_path)
    assert get_holdings(portfolio_id)[0]["identifier"] == "BANK-A"
    fake_model = FakePortfolioModel(portfolio_id)
    monkeypatch.setattr(nodes, "portfolio_llm", fake_model)
    qa_agent_before = nodes.qa_agent

    command = nodes.portfolio_agent(
        {
            "user_query": "Review my portfolio concentration.",
            "task_description": "Summarize portfolio risks educationally.",
            "portfolio_id": portfolio_id,
            "user_profile": {
                "horizon_years": 8,
                "risk_profile": "Moderate",
                "audience_level": "Beginner",
            },
            "portfolio_messages": [],
        }
    )

    assert command.goto == "synthesizer"
    assert len(fake_model.calls) == 2
    assert nodes.qa_agent is qa_agent_before

    trace_message = command.update["portfolio_messages"][-1]
    trace = trace_message.content
    assert trace.startswith("Initial Check: get_total_invested")
    assert "get_single_holding_weight" in trace.splitlines()[0]
    assert "\nPivot: None (single-pass check)" in trace
    assert "\nDrill-Down: None" in trace
    assert "\nUnexplored Next Steps: " in trace

    results = command.update["agent_results"]
    kpi_results = [result for result in results if "tool_name" in result]
    assert [result["tool_name"] for result in kpi_results] == [
        "get_total_invested",
        "get_single_holding_weight",
    ]
    assert kpi_results[0]["output"]["total_invested"] == 1000
    holding_weight = kpi_results[1]["output"]["holdings"][0]
    assert holding_weight["identifier"] == "BANK-A"
    assert holding_weight["flagged"] is True
    assert all(isinstance(result["output"], dict) for result in kpi_results)
    structured_result = next(
        result for result in results if result.get("agent") == "portfolio_agent"
    )
    assert (
        structured_result["structured_output"]["summary"]
        == "Portfolio observations are ready."
    )
