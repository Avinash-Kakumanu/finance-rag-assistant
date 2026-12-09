import os

os.environ.setdefault("OPENAI_API_KEY", "test-key")

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.graph.message import add_messages
from langgraph.types import Send

from src import config
from src.agents import nodes
from src.agents.state import AgentTask, OrchestratorDecision


def _trim_messages(messages, **kwargs):
    return list(messages)


class FakeModel:
    def __init__(self, responses=None, error=None):
        self.responses = iter(responses or [])
        self.error = error
        self.calls = []

    def with_retry(self, **kwargs):
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        if self.error is not None:
            raise self.error
        return next(self.responses)


def test_orchestrator_model_passes_zero_temperature_to_structured_call(monkeypatch):
    calls = []

    def fake_generate(_self, _messages, stop=None, run_manager=None, **kwargs):
        calls.append(kwargs)
        decision = OrchestratorDecision(tasks=[], requires_synthesis=False)
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(content="", additional_kwargs={"parsed": decision})
                )
            ]
        )

    monkeypatch.setattr(type(config.llm), "_generate", fake_generate)

    nodes.orchestrator_llm.invoke([HumanMessage(content="Explain bonds.")])

    assert len(calls) == 1
    assert calls[0]["temperature"] == 0
    assert calls[0]["response_format"] is OrchestratorDecision


def test_qa_model_passes_temperature_and_search_tool_to_model(monkeypatch):
    calls = []

    def fake_generate(_self, _messages, stop=None, run_manager=None, **kwargs):
        calls.append(kwargs)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Answer."))])

    monkeypatch.setattr(type(config.llm), "_generate", fake_generate)

    nodes.qa_llm.invoke([HumanMessage(content="Explain bonds.")])

    assert len(calls) == 1
    assert calls[0]["temperature"] == 0.1
    assert any(tool["function"]["name"] == "rag_search" for tool in calls[0]["tools"])


@pytest.mark.parametrize("portfolio_id", [None, "loaded-portfolio"])
def test_orchestrator_excludes_runtime_context_but_passes_it_to_workers(
    monkeypatch, portfolio_id
):
    profile = {"horizon": "5+ yrs", "risk_comfort": "Moderate"}
    model = FakeModel(
        responses=[
            OrchestratorDecision(
                tasks=[
                    AgentTask(
                        agent_name="qa_agent",
                        query="Explain bonds.",
                        task_description="Explain.",
                    )
                ],
                requires_synthesis=False,
            )
        ]
    )
    monkeypatch.setattr(nodes, "orchestrator_llm", model)
    monkeypatch.setattr(nodes, "trim_messages", _trim_messages)

    command = nodes.orchestrator_node(
        {
            "user_query": "Explain bonds.",
            "orchestrator_messages": [],
            "qa_messages": [],
            "portfolio_id": portfolio_id,
            "user_profile": profile,
        }
    )

    assert len(model.calls[0]) == 2
    assert model.calls[0][0].content == nodes.ORCHESTRATOR_PROMPT
    assert model.calls[0][-1] == HumanMessage(content="Explain bonds.")
    assert command.goto[0].arg["portfolio_id"] == portfolio_id
    assert command.goto[0].arg["user_profile"] == profile


@pytest.mark.parametrize(
    "model",
    [
        FakeModel(error=RuntimeError("classification failed")),
        FakeModel(responses=[OrchestratorDecision(tasks=[], requires_synthesis=True)]),
    ],
)
def test_orchestrator_falls_back_to_qa_agent(monkeypatch, model):
    monkeypatch.setattr(nodes, "trim_messages", _trim_messages)
    monkeypatch.setattr(nodes, "orchestrator_llm", model)

    command = nodes.orchestrator_node(
        {
            "user_query": "Explain bonds.",
            "orchestrator_messages": [],
            "qa_messages": [],
        }
    )

    assert command.update["requires_synthesis"] is False
    assert command.update["agent_results"] == []
    assert len(command.update["tasks"]) == 1
    assert command.update["tasks"][0].agent_name == "qa_agent"
    assert command.update["orchestrator_messages"] == [
        HumanMessage(content="Explain bonds."),
        AIMessage(content="[Previous turn routed to: qa_agent]"),
    ]
    assert len(command.goto) == 1
    assert isinstance(command.goto[0], Send)
    assert command.goto[0].arg["user_query"] == "Explain bonds."
    assert "task_description" in command.goto[0].arg
    assert command.goto[0].arg["qa_messages"] == []


@pytest.mark.parametrize(
    "agents",
    [("qa_agent",), ("portfolio_agent",), ("portfolio_agent", "qa_agent")],
)
def test_prior_routes_are_recorded_and_provided_to_next_turn(monkeypatch, agents):
    tasks = [
        AgentTask(agent_name=agent, query="First question", task_description="Investigate.")
        for agent in agents
    ]
    model = FakeModel(
        responses=[
            OrchestratorDecision(tasks=tasks, requires_synthesis=len(tasks) > 1),
            OrchestratorDecision(
                tasks=[
                    AgentTask(
                        agent_name=agents[0],
                        query="What about that?",
                        task_description="Follow up.",
                    )
                ],
                requires_synthesis=False,
            ),
        ]
    )
    monkeypatch.setattr(nodes, "trim_messages", _trim_messages)
    monkeypatch.setattr(nodes, "orchestrator_llm", model)
    first = nodes.orchestrator_node(
        {"user_query": "First question", "orchestrator_messages": [], "qa_messages": []}
    )
    marker = f"[Previous turn routed to: {', '.join(agents)}]"
    assert [message.content for message in first.update["orchestrator_messages"]] == [
        "First question",
        marker,
    ]
    history = add_messages([], first.update["orchestrator_messages"])
    history = add_messages(history, [AIMessage(content="First answer.")])

    second = nodes.orchestrator_node(
        {
            "user_query": "What about that?",
            "orchestrator_messages": history,
            "qa_messages": [],
            "portfolio_id": "loaded",
        }
    )

    assert [message.content for message in model.calls[1][1:]] == [
        "First question",
        marker,
        "First answer.",
        "What about that?",
    ]
    assert second.update["orchestrator_messages"][-1].content == (
        f"[Previous turn routed to: {agents[0]}]"
    )


def test_route_marker_survives_graph_checkpoint_for_followup(monkeypatch):
    from langgraph.checkpoint.memory import MemorySaver

    from src.agents.graph import build_graph

    model = FakeModel(
        responses=[
            OrchestratorDecision(
                tasks=[AgentTask(agent_name="qa_agent", query=query, task_description="Explain.")],
                requires_synthesis=False,
            )
            for query in ("Explain compounding.", "How does that help?")
        ]
    )

    class Worker:
        def invoke(self, state, config):
            return {
                "messages": [
                    *state["messages"],
                    AIMessage(content="It is not covered.\nSources: None (not covered in local knowledge base)"),
                ]
            }

    monkeypatch.setattr(nodes, "orchestrator_llm", model)
    monkeypatch.setattr(nodes, "qa_worker", Worker())
    monkeypatch.setattr(nodes, "trim_messages", _trim_messages)
    graph = build_graph(checkpointer=MemorySaver())
    graph_config = {"configurable": {"thread_id": "route-history-test"}}
    graph.invoke({"user_query": "Explain compounding."}, graph_config)
    graph.invoke({"user_query": "How does that help?"}, graph_config)

    previous_messages = [message.content for message in model.calls[1]]
    assert previous_messages.index("[Previous turn routed to: qa_agent]") < (
        previous_messages.index("How does that help?")
    )


def test_portfolio_worker_receives_configured_recursion_limit(monkeypatch):
    calls = []

    class Worker:
        def invoke(self, state, config):
            calls.append(config)
            return {"portfolio_messages": [], "agent_results": []}

    monkeypatch.setattr(nodes, "portfolio_worker", Worker())
    nodes.portfolio_agent(
        {
            "user_query": "Review my holdings.",
            "task_description": "Review.",
            "portfolio_id": "loaded",
        }
    )

    assert config.PORTFOLIO_RECURSION_LIMIT == 30
    assert calls == [{"recursion_limit": config.PORTFOLIO_RECURSION_LIMIT}]


def test_portfolio_tools_handle_batched_independent_calls(monkeypatch):
    class Tool:
        def invoke(self, args):
            return {"value": args["value"]}

    monkeypatch.setitem(nodes.portfolio_tools_by_name, "first", Tool())
    monkeypatch.setitem(nodes.portfolio_tools_by_name, "second", Tool())
    result = nodes.portfolio_tools_node(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "first", "id": "1", "args": {"value": 10}},
                        {"name": "second", "id": "2", "args": {"value": 20}},
                    ],
                )
            ]
        }
    )
    assert [message.tool_call_id for message in result["messages"]] == ["1", "2"]
    assert [json.loads(message.content) for message in result["messages"]] == [
        {"value": 10},
        {"value": 20},
    ]


def test_portfolio_numeric_gate_rejects_derived_complements_with_correction():
    assert config.PORTFOLIO_NUMERIC_GATE_MAX_RETRIES == 2
    messages = [
        HumanMessage(content="Review allocation."),
        AIMessage(content="", tool_calls=[{
            "name": "get_asset_allocation", "args": {}, "id": "kpi",
        }]),
        ToolMessage(content=json.dumps({"weight_pct": 49.02}), tool_call_id="kpi"),
        AIMessage(content="", tool_calls=[{
            "name": "submit_portfolio_analysis",
            "args": {
                "output_type": "text",
                "summary": "The remaining allocation is 50.98%.",
                "charts": [],
            },
            "id": "submit",
        }]),
    ]

    payload = json.loads(nodes.portfolio_tools_node({"messages": messages})["messages"][0].content)
    assert payload["status"] == "error"
    assert payload["error"] == (
        "Unsupported portfolio numeric claims: 50.98. Remove derived complements "
        "(such as 100 - X or 'Other/Remaining' slices) and cite/plot ONLY numbers "
        "returned directly by portfolio tools. Use exact or two-decimal-rounded "
        "current-turn values."
    )


def test_orchestrator_prompt_covers_followups_general_advice_and_holding_kpis():
    prompt = " ".join(nodes.ORCHESTRATOR_PROMPT.split())

    assert config.ORCHESTRATOR_PROMPT_VERSION == "orchestrator-v6"
    assert "resolve pronouns against prior conversation history" in prompt
    assert "latest [Previous turn routed to: ...] message in orchestrator_messages" in prompt
    assert "Stay with the prior specialist unless the user clearly switches domain" in prompt
    assert "Never add qa_agent just because the user says \"educationally\"" in prompt
    assert "requests about selling or rebalancing personal holdings" in prompt
    assert "general conceptual follow-ups stay ONLY on qa_agent" in prompt
    assert "go ONLY to portfolio_agent with requires_synthesis=false" in prompt
    assert "go ONLY to qa_agent with requires_synthesis=false" in prompt
    assert (
        "a personal portfolio diagnostic AND a general finance or regulatory "
        "concept/explanation"
    ) in prompt
    for example in (
        '"LIQUID-FUND"',
        '"BANK-ALPHA"',
        "Should I sell my most concentrated holding? Explain the portfolio risks educationally...",
        "Would selling some shares reduce that concentration?",
        "Does it account for the timing of my investments?",
        "Before doing that...",
        "How does compounding help beat that over time?",
        "I have ₹2 lakh saved. Should I invest in ELSS?",
        "Compare my portfolio's equity allocation with the general risks of debt funds",
        "How does XIRR describe returns for that same portfolio?",
    ):
        assert example in prompt
    assert "is a general-cash question, not a portfolio diagnostic" in prompt
    assert "refuse personalised advice and explain supported concepts" in prompt


def test_prompts_cover_conceptual_followups_and_qualitative_numbers():
    orchestrator = " ".join(nodes.ORCHESTRATOR_PROMPT.split())
    portfolio = " ".join(nodes.PORTFOLIO_PROMPT.split())
    synthesizer = " ".join(nodes.SYNTHESIZER_PROMPT.split())

    assert config.SYNTHESIZER_PROMPT_VERSION == "synthesizer-v5"
    assert "portfolio is loaded or a user profile is set" in orchestrator
    assert "hypothetical or general scenarios" in orchestrator
    assert "emergency-fund sizing, inflation, and compounding go ONLY to qa_agent" in orchestrator
    assert "unless the user explicitly requests personal portfolio, holdings, or KPI diagnostics too" in orchestrator
    assert "Batch independent KPI tool calls together in the same model response" in portfolio
    assert "make dependent calls after their required results, then submit" in portfolio
    assert "Paraphrase numeric profile details qualitatively" in portfolio
    assert "non-integer KPI percentages consistently to 2 decimal places" in portfolio
    assert "Never invent or copy illustrative rupee or time examples" in synthesizer
    assert "cite only numbers returned by portfolio tools" in synthesizer
    assert "round KPI values to 2 decimal places" in synthesizer
    assert "such as ₹10,000, 18 months, or Year 1" in synthesizer


def test_prompts_cover_scenarios_grounding_and_concise_qa():
    orchestrator = " ".join(nodes.ORCHESTRATOR_PROMPT.split())
    qa = " ".join(nodes.QA_PROMPT.split())

    assert '"₹500 monthly SIP"' in orchestrator
    assert '"₹1,000 kept as cash"' in orchestrator
    assert "even when a portfolio is loaded or a user profile is set" in orchestrator
    assert "about 100–160 words" in qa
    assert "2–3 short paragraphs or up to 4 short bullets" in qa
    assert "Connect retrieved facts to the user's stated amount or scenario" in qa
    for figure in ("10% tax", "₹1 lakh", "12.5%"):
        assert figure in qa
    assert "Direct versus Regular fees, live NAV, and return figures" in qa
    assert "do not provide a memory-based estimate or general explanation" in qa
    assert "refuse personalised advice, explain the supported concepts" in qa
    assert "cite the retrieved Document, Chunk, Pages, and Section" in qa


@pytest.mark.parametrize("separator", [" ", "\n", "\n\n"])
def test_qa_normalization_separates_inline_and_standalone_disclaimers(separator):
    question = HumanMessage(content="Question")
    retrieval = (
        "Result 1\nDocument: sample\nChunk: sample:1\nPages: 2-2\n"
        "Section: Bonds\nText: A bond is debt."
    )
    source = "Sources: Document: sample; Chunk: sample:1; Pages: 2-2; Section: Bonds"
    answer = f"A bond is debt.\n{source}{separator}{nodes._QA_DISCLAIMER}"
    messages = [
        question,
        AIMessage(
            content="",
            tool_calls=[{"name": "rag_search", "args": {"query": "bonds"}, "id": "1"}],
        ),
        ToolMessage(content=retrieval, tool_call_id="1"),
    ]

    normalized = nodes._normalize_qa_sources(answer, messages, question)

    assert normalized == f"A bond is debt.\n{source}\n\n{nodes._QA_DISCLAIMER}"
    assert nodes._normalize_qa_sources(normalized, messages, question) == normalized


def test_qa_normalization_separates_disclaimer_in_safe_refusal():
    question = HumanMessage(content="Question")
    answer = "Unverified answer."

    normalized = nodes._normalize_qa_sources(answer, [question], question)

    assert normalized.endswith(
        "Sources: None (not covered in local knowledge base)\n\n"
        + nodes._QA_DISCLAIMER
    )


def test_qa_normalization_preserves_disclaimer_when_rebuilding_citation():
    question = HumanMessage(content="Question")
    retrieval = (
        "Result 1\nDocument: sample\nChunk: sample:1\nPages: 2-2\n"
        "Section: Bonds\nText: A bond is debt."
    )
    answer = (
        "A bond is debt.\n**Sources:** Document: sample; Pages: 2-2 "
        + nodes._QA_DISCLAIMER
    )
    messages = [question, ToolMessage(content=retrieval, tool_call_id="1", name="rag_search")]

    normalized = nodes._normalize_qa_sources(answer, messages, question)

    assert normalized == (
        "A bond is debt.\n"
        "Sources: Document: sample; Chunk: sample:1; Pages: 2-2; Section: Bonds\n\n"
        + nodes._QA_DISCLAIMER
    )


@pytest.mark.parametrize("with_retrieval", [True, False])
@pytest.mark.parametrize("disclaimer", [nodes._QA_DISCLAIMER, config.EDUCATIONAL_DISCLAIMER])
def test_qa_normalization_moves_fast_path_source_before_disclaimer(with_retrieval, disclaimer):
    question = HumanMessage(content="Question")
    retrieval = (
        "Result 1\nDocument: sample\nChunk: sample:1\nPages: 2-2\n"
        "Section: Bonds\nText: A bond is debt."
    )
    source = (
        "Sources: Document: sample; Chunk: sample:1; Pages: 2-2; Section: Bonds"
        if with_retrieval
        else "Sources: None (not covered in local knowledge base)"
    )
    answer = f"A bond is debt.\n\n{disclaimer}\n{source}"
    messages = [question]
    if with_retrieval:
        messages.append(ToolMessage(content=retrieval, tool_call_id="1", name="rag_search"))

    normalized = nodes._normalize_qa_sources(answer, messages, question)

    assert normalized == f"A bond is debt.\n{source}\n\n{disclaimer}"
    assert nodes._normalize_qa_sources(normalized, messages, question) == normalized


def test_qa_agent_returns_command_with_messages_and_result(monkeypatch):
    monkeypatch.setattr(nodes, "trim_messages", _trim_messages)
    model = FakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "rag_search",
                        "args": {"query": "bonds", "strategy": "dense"},
                        "id": "call-1",
                    }
                ],
            ),
            AIMessage(content="A bond is a debt instrument."),
        ]
    )
    monkeypatch.setattr(nodes, "qa_llm", model)

    class FakeTool:
        def invoke(self, args):
            assert args["query"] == "bonds"
            return "Retrieved bond evidence."

    monkeypatch.setitem(nodes.tools_by_name, "rag_search", FakeTool())

    command = nodes.qa_agent(
        {
            "user_query": "What is a bond?",
            "task_description": "Find a concise definition.",
            "qa_messages": [],
        }
    )

    assert command.goto == "synthesizer"
    assert len(command.update["qa_messages"]) == 2
    assert isinstance(command.update["qa_messages"][0], HumanMessage)
    assert command.update["qa_messages"][1].content == "A bond is a debt instrument."
    assert command.update["agent_results"] == [
        {
            "agent_name": "qa_agent",
            "query": "What is a bond?",
            "task_description": "Find a concise definition.",
            "answer": "A bond is a debt instrument.",
        }
    ]


def test_synthesizer_passes_through_single_result_without_llm(monkeypatch):
    model = FakeModel(error=AssertionError("LLM should not be called"))
    monkeypatch.setattr(nodes, "synthesizer_llm", model)

    result = nodes.synthesizer_node(
        {
            "user_query": "What is a bond?",
            "requires_synthesis": False,
            "agent_results": [{"answer": "A bond is a debt instrument."}],
        }
    )

    assert result["final_answer"] == "A bond is a debt instrument."
    assert result["orchestrator_messages"][0].content == result["final_answer"]
    assert model.calls == []


def test_synthesizer_merges_results_when_required(monkeypatch):
    model = FakeModel(responses=[AIMessage(content="Combined answer.")])
    monkeypatch.setattr(nodes, "synthesizer_llm", model)

    result = nodes.synthesizer_node(
        {
            "user_query": "Compare bonds and stocks.",
            "requires_synthesis": True,
            "agent_results": [
                {"answer": "Bonds represent debt."},
                {"answer": "Stocks represent ownership."},
            ],
        }
    )

    assert result["final_answer"] == "Combined answer."
    assert result["orchestrator_messages"][0].content == "Combined answer."
    assert len(model.calls) == 1


def test_synthesizer_combines_qa_and_portfolio_and_preserves_charts(monkeypatch):
    model = FakeModel(responses=[AIMessage(content="Merged educational summary.")])
    monkeypatch.setattr(nodes, "synthesizer_llm", model)
    structured_output = {
        "output_type": "mixed",
        "summary": "Portfolio summary.",
        "charts": [{"chart_type": "bar", "title": "Allocation"}],
    }

    result = nodes.synthesizer_node(
        {
            "user_query": "Explain my allocation and its significance.",
            "requires_synthesis": True,
            "agent_results": [
                {
                    "agent_name": "qa_agent",
                    "answer": "Equity represents ownership.",
                },
                {
                    "agent": "portfolio_agent",
                    "structured_output": structured_output,
                },
            ],
        }
    )

    assert result["final_answer"] == "Merged educational summary."
    assert result["agent_results"] == [
        {
            "agent": "portfolio_agent",
            "structured_output": {
                **structured_output,
                "summary": "Merged educational summary.",
            },
        }
    ]
    assert "Never recommend buying, selling, diversifying, or rebalancing" in (
        model.calls[0][0].content
    )


def test_portfolio_agent_falls_back_to_saved_holdings_without_tool_calls(monkeypatch):
    import json
    from types import SimpleNamespace

    from src.agents import portfolio_tools

    worker = SimpleNamespace(invoke=lambda *args, **kwargs: {
        "portfolio_messages": [],
        "agent_results": [{
            "agent_name": "portfolio_agent",
            "structured_output": {"summary": "Please specify a holding."},
        }],
    })
    monkeypatch.setattr(nodes, "portfolio_worker", worker)
    monkeypatch.setattr(portfolio_tools, "get_single_holding_weight", SimpleNamespace(
        invoke=lambda args: json.dumps({
            "status": "ok",
            "holdings": [{"identifier": "HDFCBANK", "weight_pct": 42.0}],
        }),
    ))
    monkeypatch.setattr(portfolio_tools, "get_asset_allocation", SimpleNamespace(
        invoke=lambda args: json.dumps({"status": "ok", "allocation": {"Equity": 100.0}}),
    ))
    result = nodes.portfolio_agent({
        "user_query": "Review my holdings.",
        "task_description": "Review.",
        "portfolio_id": "loaded",
    })
    assert "HDFCBANK" in result.update["agent_results"][0]["structured_output"]["summary"]
