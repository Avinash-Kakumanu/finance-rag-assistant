import json
from types import SimpleNamespace

import pytest
import requests
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agents import guardrails, market_tools, news_tools, nodes, portfolio_extraction
from src.agents.graph import finance_graph
from src.agents.main import RAGSession
from src.agents.state import AgentTask, OrchestratorDecision


@pytest.fixture(autouse=True)
def clear_caches(monkeypatch):
    guardrails.clear_response_cache()
    monkeypatch.setattr(market_tools, "_cache", {})
    monkeypatch.setattr(news_tools, "_cache", None)
    monkeypatch.delenv("ALPHAVANTAGE_API_KEY", raising=False)
    yield
    guardrails.clear_response_cache()


def _call(name, args, call_id):
    return {"name": name, "args": args, "id": call_id}


def _clean(text):
    assert isinstance(text, str) and text.strip()
    assert "traceback" not in text.casefold()
    assert "exception:" not in text.casefold()


@pytest.mark.parametrize("failure", ["timeout", "429"])
def test_market_and_news_outages_return_plain_english(monkeypatch, failure):
    def failing_get(*args, **kwargs):
        if failure == "timeout":
            raise requests.Timeout("simulated timeout")
        response = requests.Response()
        response.status_code = 429
        response.url = "https://example.invalid/"
        return response

    monkeypatch.setattr(requests, "get", failing_get)
    market = market_tools.get_market_snapshot.invoke({"tickers": ["TCS.NS"]})
    assert market["status"] == "unavailable"
    market_messages = [
        HumanMessage(content="What is the price?"),
        AIMessage(content="", tool_calls=[_call("get_market_snapshot", {"tickers": ["TCS.NS"]}, "fetch")]),
        ToolMessage(content=json.dumps(market), tool_call_id="fetch"),
        AIMessage(content="", tool_calls=[_call("submit_market_analysis", {"summary": "Price is 999."}, "submit")]),
    ]
    market_reply = json.loads(nodes.market_tools_node({"messages": market_messages})["messages"][0].content)
    assert market_reply["status"] == "submitted"
    assert "unavailable" in market_reply["summary"].casefold()
    _clean(market_reply["summary"])

    news = news_tools.fetch_market_news.invoke({})
    assert news["status"] == "unavailable"
    news_messages = [
        HumanMessage(content="What is the news?"),
        AIMessage(content="", tool_calls=[_call("fetch_market_news", {}, "fetch")]),
        ToolMessage(content=json.dumps(news), tool_call_id="fetch"),
        AIMessage(content="", tool_calls=[_call(
            "submit_news_analysis", {"summary": "The news is unavailable.", "citations": []}, "submit"
        )]),
    ]
    news_reply = json.loads(nodes.news_tools_node({
        "messages": news_messages, "news_pasted": False, "news_user_text": "What is the news?",
    })["messages"][0].content)
    assert news_reply["status"] == "submitted"
    assert "unavailable" in news_reply["summary"].casefold()
    _clean(news_reply["summary"])


def _qa_router(monkeypatch):
    class Router:
        def invoke(self, messages):
            return OrchestratorDecision(
                tasks=[AgentTask(agent_name="qa_agent", query="Explain my investments", task_description="Explain.")],
                requires_synthesis=False,
            )

    monkeypatch.setattr(nodes, "orchestrator_llm", Router())
    monkeypatch.setattr(nodes, "trim_messages", lambda messages, **kwargs: list(messages))


def test_llm_runtime_error_yields_clean_fallback(monkeypatch):
    _qa_router(monkeypatch)

    class BrokenWorker:
        def invoke(self, *args, **kwargs):
            raise RuntimeError("Simulated model outage")

    monkeypatch.setattr(nodes, "qa_worker", BrokenWorker())
    answer = RAGSession().ask("Explain my investments")
    _clean(answer)
    assert any(word in answer.casefold() for word in ("unable", "could not", "cannot", "sorry", "unavailable"))
    assert "Simulated model outage" not in answer


@pytest.mark.parametrize("filename,content", [
    ("empty.csv", b""),
    ("malformed.csv", b"\xff\xfe\x00broken"),
])
def test_bad_csv_uploads_raise_clean_portfolio_error(tmp_path, filename, content):
    path = tmp_path / filename
    path.write_bytes(content)
    with pytest.raises(portfolio_extraction.PortfolioExtractionError) as error:
        portfolio_extraction.extract_draft_holdings(path)
    _clean(str(error.value))


@pytest.mark.parametrize("reason", ["PDF is corrupted or unreadable.", "PDF is password protected."])
def test_bad_pdf_uploads_raise_clean_portfolio_error(tmp_path, monkeypatch, reason):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4 invalid content")
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "offline-test-key")

    def fail(*args, **kwargs):
        raise RuntimeError(reason)

    monkeypatch.setattr(portfolio_extraction, "extract_pdf", fail)
    with pytest.raises(portfolio_extraction.PortfolioExtractionError) as error:
        portfolio_extraction.extract_draft_holdings(path)
    assert reason in str(error.value)
    _clean(str(error.value))


def test_independent_sessions_isolate_portfolio_goal_history_and_cache(monkeypatch):
    _qa_router(monkeypatch)
    calls = []

    class Worker:
        def invoke(self, state, config):
            calls.append(1)
            answer = "Portfolio ALPHA is private." if len(calls) == 1 else "Please provide your portfolio."
            return {"messages": [
                *state["messages"],
                AIMessage(content=answer + "\nSources: None (not covered in local knowledge base)"),
            ]}

    monkeypatch.setattr(nodes, "qa_worker", Worker())
    portfolio_id = portfolio_extraction.save_verified_holdings([{
        "asset_type": "Equity", "identifier": "ALPHA",
        "category_or_sector": "Technology", "units": 10,
        "buy_price_or_rate": 100, "buy_date": "2024-01-01", "current_value": 1500,
    }])
    profile = {"active_goal": {"goal_label": "Private education goal", "years": 8}}
    user_a, user_b = RAGSession(), RAGSession()
    answer_a = user_a.ask("Explain my investments", portfolio_id=portfolio_id, user_profile=profile)
    answer_b = user_b.ask("Explain my investments")
    state_a = finance_graph.get_state({"configurable": {"thread_id": user_a.thread_id}}).values
    state_b = finance_graph.get_state({"configurable": {"thread_id": user_b.thread_id}}).values

    assert "ALPHA" in answer_a
    assert "ALPHA" not in answer_b and answer_a != answer_b
    assert len(calls) == 2
    assert state_a["portfolio_id"] == portfolio_id
    assert state_a["user_profile"]["active_goal"] == profile["active_goal"]
    assert not state_b.get("portfolio_id") and not state_b.get("user_profile")
    assert portfolio_id not in str(state_b)
    assert "Private education goal" not in str(state_b)
    assert "ALPHA" not in str(state_b)
