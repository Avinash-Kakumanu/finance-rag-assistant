import os

os.environ.setdefault("OPENAI_API_KEY", "test-key")

from langchain_core.messages import AIMessage

from src import config
from src.agents import nodes


class FakeSynthesizer:
    def __init__(self, responses=None, error=None):
        self.responses = iter(responses or [])
        self.error = error
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        if self.error is not None:
            raise self.error
        return next(self.responses)


def test_empty_agent_results_return_safe_apology_without_llm(monkeypatch):
    synthesizer = FakeSynthesizer(error=AssertionError("LLM must not be called"))
    monkeypatch.setattr(nodes, "synthesizer_llm", synthesizer)

    result = nodes.synthesizer_node({"agent_results": []})

    assert result["final_answer"] == (
        "I'm sorry, but I couldn't find enough information to answer."
    )
    assert synthesizer.calls == []


def test_qa_only_agent_result_passes_through_without_llm(monkeypatch):
    synthesizer = FakeSynthesizer(error=AssertionError("LLM must not be called"))
    monkeypatch.setattr(nodes, "synthesizer_llm", synthesizer)
    answer = "XIRR reflects the timing of cash flows."

    result = nodes.synthesizer_node(
        {
            "user_query": "What does XIRR measure?",
            "requires_synthesis": False,
            "agent_results": [
                {"agent_name": "qa_agent", "answer": answer},
            ],
        }
    )

    assert result["final_answer"] == answer
    assert result["orchestrator_messages"] == [AIMessage(content=answer)]
    assert synthesizer.calls == []


def test_portfolio_only_summary_passes_through_without_llm(monkeypatch):
    synthesizer = FakeSynthesizer(error=AssertionError("LLM must not be called"))
    monkeypatch.setattr(nodes, "synthesizer_llm", synthesizer)
    summary = "Your largest holding represents 50% of current portfolio value."

    result = nodes.synthesizer_node(
        {
            "user_query": "Summarize my portfolio concentration.",
            "requires_synthesis": True,
            "agent_results": [
                {
                    "agent": "portfolio_agent",
                    "structured_output": {
                        "output_type": "mixed",
                        "summary": summary,
                        "charts": [],
                    },
                }
            ],
        }
    )

    assert result["final_answer"] == summary
    assert result["orchestrator_messages"] == [AIMessage(content=summary)]
    assert synthesizer.calls == []


def test_synthesizer_prompt_preserves_kpis_and_forbids_placeholder_images():
    prompt = nodes.SYNTHESIZER_PROMPT
    assert "Preserve every computed portfolio KPI, percentage, and amount" in prompt
    assert "never drop an entire KPI" in prompt
    for metric in (
        "cagr_pct",
        "xirr_pct",
        "weight_pct",
        "total_invested",
        "current_value",
        "absolute_return_pct",
    ):
        assert metric in prompt
    assert "only when that representation is numerically exact" in prompt
    assert "Never output markdown image tags (![...](...))" in prompt
    assert "via.placeholder.com" in prompt
    assert 'UI renders structured_output["charts"] separately' in prompt
    assert "Never expose raw JSON keys or internal tool names" in prompt
    assert config.EDUCATIONAL_DISCLAIMER in prompt


def test_hybrid_syncs_summary_preserves_charts_and_disclaimer(monkeypatch):
    final_answer = (
        "XIRR accounts for dated cash flows. The portfolio XIRR is 12.5%."
        f"\n\n{config.EDUCATIONAL_DISCLAIMER}"
    )
    synthesizer = FakeSynthesizer(responses=[AIMessage(content=final_answer)])
    monkeypatch.setattr(nodes, "synthesizer_llm", synthesizer)
    charts = [
        {
            "chart_type": "bar",
            "title": "Portfolio XIRR",
            "unit": "pct",
            "data": [{"label": "Portfolio", "value": 12.5}],
            "caption": "Portfolio return metric.",
        }
    ]
    portfolio_output = {
        "output_type": "mixed",
        "summary": "Original portfolio summary.",
        "charts": charts,
    }

    result = nodes.synthesizer_node(
        {
            "user_query": "Explain XIRR and relate it to my portfolio.",
            "requires_synthesis": True,
            "agent_results": [
                {
                    "agent_name": "qa_agent",
                    "answer": "XIRR accounts for the timing of cash flows.",
                },
                {
                    "agent": "portfolio_agent",
                    "structured_output": portfolio_output,
                },
            ],
        }
    )

    merged_output = result["agent_results"][0]["structured_output"]
    assert len(synthesizer.calls) == 1
    assert result["final_answer"] == final_answer
    assert merged_output["summary"] == result["final_answer"]
    assert merged_output["charts"] is charts
    assert merged_output["charts"] == charts
    assert portfolio_output["summary"] == "Original portfolio summary."
    assert result["orchestrator_messages"] == [AIMessage(content=final_answer)]
    assert result["final_answer"].endswith(config.EDUCATIONAL_DISCLAIMER)
    assert config.EDUCATIONAL_DISCLAIMER in synthesizer.calls[0][0].content
