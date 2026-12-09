import logging
import os

import pytest

os.environ.setdefault("OPENAI_API_KEY", "test-key")

from src import config
from src.agents import guardrails
from src.agents import main as main_module


class FakeGraph:
    def __init__(self, results=None):
        self.results = iter(results or [])
        self.calls = []

    def invoke(self, input_value, config):
        self.calls.append((input_value, config))
        return next(self.results)


def test_one_shot_query_returns_final_answer(monkeypatch, capsys):
    graph = FakeGraph([{"final_answer": "A bond is a debt instrument."}])
    monkeypatch.setattr(main_module, "finance_graph", graph)

    answer = main_module.main(["--query", "What is a bond?"])

    expected_answer = (
        "A bond is a debt instrument.\n\n"
        "Disclaimer: This analysis is for educational purposes only and is not investment advice."
    )
    assert answer == expected_answer
    assert capsys.readouterr().out.strip() == expected_answer
    assert graph.calls[0][0] == {"user_query": "What is a bond?"}


def test_continuous_loop_can_be_exited_and_reuses_thread_id(
    monkeypatch,
    capsys,
):
    graph = FakeGraph(
        [
            {"final_answer": "First answer."},
            {"final_answer": "Second answer."},
        ]
    )
    monkeypatch.setattr(main_module, "finance_graph", graph)
    inputs = iter(["First query", "Second query", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(inputs))

    result = main_module.main([])

    assert result is None
    assert len(graph.calls) == 2
    assert "First answer." in capsys.readouterr().out
    first_thread_id = graph.calls[0][1]["configurable"]["thread_id"]
    assert all(
        call_config["configurable"]["thread_id"] == first_thread_id
        for _, call_config in graph.calls
    )


def test_thread_id_is_passed_with_expected_invoke_shape(monkeypatch):
    graph = FakeGraph([{"final_answer": "Answer."}])
    monkeypatch.setattr(main_module, "finance_graph", graph)

    main_module.main(["--query", "Question"])

    input_value, config = graph.calls[0]
    assert input_value == {"user_query": "Question"}
    assert set(input_value) == {"user_query"}
    assert isinstance(config["configurable"]["thread_id"], str)
    assert config["configurable"]["thread_id"]


@pytest.mark.parametrize("method_name", ["ask", "ask_with_charts"])
def test_prompt_version_metadata_is_attached(monkeypatch, method_name):
    guardrails.clear_response_cache()
    graph = FakeGraph([{"final_answer": "Answer."}])
    monkeypatch.setattr(main_module, "finance_graph", graph)

    getattr(main_module.RAGSession(), method_name)("Prompt metadata query")

    metadata = graph.calls[0][1]["metadata"]
    assert metadata == {
        "session_id": graph.calls[0][1]["configurable"]["thread_id"],
        "guardrail_status": "passed",
        "cache_hit": False,
        "prompt_version": config.ORCHESTRATOR_PROMPT_VERSION,
        "qa_prompt_version": config.QA_PROMPT_VERSION,
        "portfolio_prompt_version": config.PORTFOLIO_PROMPT_VERSION,
        "tax_prompt_version": config.TAX_PROMPT_VERSION,
        "market_prompt_version": config.MARKET_PROMPT_VERSION,
        "news_prompt_version": config.NEWS_PROMPT_VERSION,
        "synthesizer_prompt_version": config.SYNTHESIZER_PROMPT_VERSION,
        "extraction_prompt_version": config.EXTRACTION_PROMPT_VERSION,
        "query_hash": guardrails.query_hash("Prompt metadata query"),
        "sample_rate": config.LANGSMITH_PROD_SAMPLE_RATE,
    }
    guardrails.clear_response_cache()


@pytest.mark.parametrize("method_name", ["ask", "ask_with_charts"])
def test_cache_hit_is_logged_without_another_graph_call(
    monkeypatch,
    caplog,
    method_name,
):
    guardrails.clear_response_cache()
    graph = FakeGraph([{"final_answer": "Cached answer."}])
    monkeypatch.setattr(main_module, "finance_graph", graph)
    session = main_module.RAGSession()

    with caplog.at_level(logging.WARNING, logger=main_module.__name__):
        first = getattr(session, method_name)("Cache hit log query")
        second = getattr(session, method_name)("Cache hit log query")

    assert first == second
    assert len(graph.calls) == 1
    assert any(
        getattr(record, "guardrail_event", {}).get("event") == "cache_hit"
        for record in caplog.records
    )
    guardrails.clear_response_cache()


def test_trace_sampling_is_deterministic_and_respects_eval_and_disabled_env(
    monkeypatch,
):
    digest = "f" * 16
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_PROJECT", "prod")
    monkeypatch.setenv("LANGSMITH_PROJECT", "prod")
    assert main_module._should_trace_request(digest, False) is False
    assert (
        main_module._should_trace_request(
            guardrails.query_hash("stable deterministic sample"), False
        )
        is main_module._should_trace_request(
            guardrails.query_hash("stable deterministic sample"), False
        )
    )
    assert main_module._should_trace_request(digest, True) is True

    monkeypatch.setenv("LANGCHAIN_PROJECT", f"offline{config.LANGSMITH_EVAL_PROJECT_SUFFIX}")
    assert main_module._should_trace_request(digest, False) is True

    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    assert main_module._should_trace_request(digest, True) is False


def test_traceable_request_masks_inputs_and_does_not_send_when_disabled(
    monkeypatch,
):
    graph = FakeGraph([{"final_answer": "Safe response."}])
    monkeypatch.setattr(main_module, "finance_graph", graph)
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    captured = {}

    def traceable_stub(**trace_options):
        def decorate(func):
            def invoke(self, text, *args, **kwargs):
                kwargs.pop("langsmith_extra", None)
                captured["inputs"] = trace_options["process_inputs"](
                    {"text": text, "args": args, "kwargs": kwargs}
                )
                result = func(self, text, *args, **kwargs)
                captured["outputs"] = trace_options["process_outputs"](
                    {"output": result}
                )
                return result

            return invoke

        return decorate

    monkeypatch.setattr(main_module, "traceable", traceable_stub)
    session = main_module.RAGSession()

    result = session.ask("Explain KYC without using PAN ABCDE1234F")

    assert result.startswith("I cannot help")
    assert graph.calls == []
    assert "ABCDE1234F" not in repr(captured["inputs"])
    assert "[REDACTED_PII]" in repr(captured["inputs"])
    assert "ABCDE1234F" not in repr(captured["outputs"])

    graph.results = iter([{"final_answer": "A general explanation."}])
    answer = session.ask("What does KYC mean?")
    assert answer.startswith("A general explanation.")
    assert len(graph.calls) == 1


def test_unsampled_exception_is_traced_and_reraised_without_network(monkeypatch):
    from contextlib import contextmanager, nullcontext

    metadata = []
    monkeypatch.setattr(main_module, "_should_trace_request", lambda _hash, forced: forced)
    monkeypatch.setattr(main_module, "traceable", lambda **kwargs: lambda func: lambda *args, langsmith_extra=None, **kw: func(*args, **kw))
    monkeypatch.setattr(main_module, "tracing_context", lambda **kwargs: nullcontext())

    @contextmanager
    def fake_trace(*args, **kwargs):
        metadata.append(kwargs["metadata"])
        yield

    monkeypatch.setattr(main_module, "trace", fake_trace)

    @main_module._sampled_traceable
    def fail(_self, text):
        raise ValueError("unavailable")

    with pytest.raises(ValueError, match="unavailable"):
        fail(object(), "Tell me about savings")
    assert metadata[0]["sample_rate"] == 1.0
    assert metadata[0]["guardrail_status"] == "passed"
