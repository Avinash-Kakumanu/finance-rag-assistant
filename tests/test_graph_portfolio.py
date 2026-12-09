import os
from uuid import uuid4

os.environ.setdefault("OPENAI_API_KEY", "test-key")

import csv
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Send

from src.agents import graph as graph_module
from src.agents import nodes
from src.agents.state import AgentTask, OrchestratorDecision


class FakeModel:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return self.response


class FakePortfolioModel:
    def __init__(self, portfolio_id):
        self.portfolio_id = portfolio_id
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        current_input = str(messages[-1].content)
        if len(self.calls) == 1:
            assert f"portfolio_id: {self.portfolio_id}" in current_input
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_total_invested",
                        "args": {"portfolio_id": self.portfolio_id},
                        "id": "total-invested-call",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="Portfolio tools were evaluated.")


def _create_portfolio(tmp_path):
    row = {
        "asset_type": "Equity",
        "identifier": "BANK-A",
        "category_or_sector": "Banking",
        "units": "10",
        "buy_price_or_rate": "100",
        "buy_date": "2024-01-01",
        "current_value": "1500",
    }
    csv_path = tmp_path / "holdings.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    from src.agents.portfolio_extraction import ingest_portfolio_csv

    return ingest_portfolio_csv(csv_path)


def test_graph_routes_portfolio_query_and_synthesizes_tool_results(
    tmp_path,
    monkeypatch,
):
    portfolio_id = _create_portfolio(tmp_path)
    decision = OrchestratorDecision(
        tasks=[
            AgentTask(
                agent_name="portfolio_agent",
                query="Review my holdings concentration.",
                task_description="Analyze the uploaded portfolio.",
            )
        ],
        requires_synthesis=False,
    )
    orchestrator = FakeModel(decision)
    portfolio_model = FakePortfolioModel(portfolio_id)
    synthesizer = FakeModel(AIMessage(content="Portfolio summary."))
    monkeypatch.setattr(nodes, "orchestrator_llm", orchestrator)
    monkeypatch.setattr(nodes, "portfolio_llm", portfolio_model)
    monkeypatch.setattr(nodes, "synthesizer_llm", synthesizer)
    monkeypatch.setattr(nodes, "trim_messages", lambda messages, **kwargs: list(messages))

    compiled_graph = graph_module.build_graph(checkpointer=MemorySaver())
    result = compiled_graph.invoke(
        {
            "user_query": "Review my holdings concentration.",
            "portfolio_id": portfolio_id,
            "portfolio_messages": [],
            "user_profile": {
                "horizon_years": 8,
                "risk_profile": "Moderate",
                "audience_level": "Beginner",
            },
        },
        {"configurable": {"thread_id": str(uuid4())}},
    )

    assert len(orchestrator.calls) == 1
    assert len(portfolio_model.calls) == 2
    assert synthesizer.calls == []
    assert result["tasks"][0].agent_name == "portfolio_agent"
    assert result["requires_synthesis"] is True
    assert result["final_answer"] == "Portfolio tools were evaluated."
    assert result["agent_results"][0]["tool_name"] == "get_total_invested"
    assert result["agent_results"][0]["output"]["total_invested"] == 1000
    assert result["agent_results"][-1]["structured_output"]["summary"] == (
        "Portfolio tools were evaluated."
    )
    trace = result["portfolio_messages"][-1].content
    assert trace.startswith("Initial Check: get_total_invested")
    assert "\nPivot: None (single-pass check)" in trace
    assert "\nDrill-Down: None" in trace
    assert "\nUnexplored Next Steps: " in trace


def test_orchestrator_keeps_document_questions_on_qa_path(monkeypatch):
    decision = OrchestratorDecision(
        tasks=[
            AgentTask(
                agent_name="qa_agent",
                query="What is a bond?",
                task_description="Answer from financial documents.",
            )
        ],
        requires_synthesis=False,
    )
    monkeypatch.setattr(nodes, "orchestrator_llm", FakeModel(decision))
    monkeypatch.setattr(nodes, "trim_messages", lambda messages, **kwargs: list(messages))

    command = nodes.orchestrator_node(
        {
            "user_query": "What is a bond?",
            "orchestrator_messages": [],
            "qa_messages": [],
        }
    )

    assert command.goto[0].node == "qa_agent"
    assert isinstance(command.goto[0], Send)
    assert command.update["requires_synthesis"] is False
    assert command.goto[0].arg["portfolio_id"] is None
    assert command.goto[0].arg["portfolio_messages"] == []
