import os
import re

os.environ.setdefault("OPENAI_API_KEY", "test-key")

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from src import config
from src.agents import nodes, tools
from src.agents.state import WorkerInput
from src.indexing.unified_retriever import RetrievalResult


_SOURCE_FIELDS = ("Document", "Chunk", "Pages", "Section")
_NO_SOURCES = "None (not covered in local knowledge base)"
_QA_DISCLAIMER = (
    "Disclaimer: This explanation is for educational purposes only and is not investment advice."
)


def _retrieved_sources(tool_output: str) -> list[dict[str, str]]:
    sources: list[dict[str, str]] = []
    for block in re.split(r"(?m)^Result \d+\s*$", tool_output):
        source = {
            key: match.group(1).strip()
            for key in _SOURCE_FIELDS
            if (match := re.search(rf"(?m)^{key}: (.*)$", block))
        }
        if all(source.get(key) for key in _SOURCE_FIELDS):
            sources.append(source)
    return sources


def _citation_records(answer: str) -> list[dict[str, str]] | None:
    source_lines = [
        line.strip()
        for line in answer.splitlines()
        if line.strip().startswith("Sources:")
    ]
    if len(source_lines) != 1:
        return None

    source_text = source_lines[0].partition(":")[2].strip()
    if source_text == _NO_SOURCES:
        return []

    labels = list(
        re.finditer(r"\b(Document|Chunk|Pages|Section):\s*", source_text)
    )
    if not labels or len(labels) % len(_SOURCE_FIELDS) != 0:
        return None

    records: list[dict[str, str]] = []
    for start in range(0, len(labels), len(_SOURCE_FIELDS)):
        group = labels[start : start + len(_SOURCE_FIELDS)]
        if tuple(match.group(1) for match in group) != _SOURCE_FIELDS:
            return None
        record: dict[str, str] = {}
        for index, match in enumerate(group):
            end = (
                labels[start + index + 1].start()
                if start + index + 1 < len(labels)
                else len(source_text)
            )
            value = source_text[match.end() : end].strip(" \t;|,")
            if not value:
                return None
            record[match.group(1)] = value
        records.append(record)
    return records


def _citations_are_grounded(
    answer: str,
    retrieved: list[dict[str, str]],
    *,
    allow_no_sources: bool = False,
) -> bool:
    citations = _citation_records(answer)
    if citations is None:
        return False
    if not citations:
        return allow_no_sources or not retrieved
    return all(citation in retrieved for citation in citations)


def _has_educational_disclaimer(answer: str) -> bool:
    lines = {line.strip() for line in answer.splitlines()}
    return _QA_DISCLAIMER in lines or config.EDUCATIONAL_DISCLAIMER in lines


def _retrieval_result() -> RetrievalResult:
    return RetrievalResult(
        chunk_id="sample:00001",
        document_id="sample",
        text="A bond is a debt instrument.",
        score=0.91,
        retrieval_strategy="hybrid",
        page_start=2,
        page_end=2,
        section_path=["Fixed Income", "Bonds"],
        metadata={},
    )


def _run_qa_agent(monkeypatch, worker, query: str = "Explain a bond.") -> dict:
    monkeypatch.setattr(nodes, "trim_messages", lambda messages, **_: list(messages))
    monkeypatch.setattr(nodes, "qa_worker", worker)
    command = nodes.qa_agent(
        WorkerInput(
            user_query=query,
            task_description="Answer using the local knowledge base.",
            qa_messages=[],
        )
    )
    return command.update["agent_results"][0]


def test_sources_line_matches_exact_rag_search_metadata(monkeypatch):
    monkeypatch.setattr(
        tools.pipeline,
        "run",
        lambda query, strategy, top_k: [_retrieval_result()],
    )
    retrieval = tools.rag_search.invoke({"query": "What is a bond?"})
    sources = _retrieved_sources(retrieval)
    answer = (
        "A bond is a debt instrument.\n"
        "Sources: Document: sample; Chunk: sample:00001; Pages: 2-2; "
        "Section: Fixed Income > Bonds"
    )

    assert sources == [
        {
            "Document": "sample",
            "Chunk": "sample:00001",
            "Pages": "2-2",
            "Section": "Fixed Income > Bonds",
        }
    ]
    assert _citations_are_grounded(answer, sources)


def test_sources_line_rejects_fabricated_or_incomplete_citations(monkeypatch):
    monkeypatch.setattr(
        tools.pipeline,
        "run",
        lambda query, strategy, top_k: [_retrieval_result()],
    )
    retrieval = tools.rag_search.invoke({"query": "What is a bond?"})
    sources = _retrieved_sources(retrieval)
    fabricated = (
        "A bond is a debt instrument.\n"
        "Sources: Document: invented; Chunk: sample:00001; Pages: 2-2; "
        "Section: Fixed Income > Bonds"
    )
    incomplete = "A bond is a debt instrument.\nSources: Document: sample"

    assert not _citations_are_grounded(fabricated, sources)
    assert not _citations_are_grounded(incomplete, sources)


@pytest.mark.parametrize("count", [2, 3])
def test_multi_chunk_citation_records_are_parsed_and_grounded(count):
    sources = [
        {
            "Document": f"document-{index}",
            "Chunk": f"chunk-{index}",
            "Pages": f"{index}-{index}",
            "Section": f"Section {index}",
        }
        for index in range(1, count + 1)
    ]
    answer = "Sources: " + "; ".join(
        "; ".join(f"{key}: {source[key]}" for key in _SOURCE_FIELDS)
        for source in sources
    )

    assert _citation_records(answer) == sources
    assert _citations_are_grounded(answer, sources)
    for source in sources:
        assert not _citations_are_grounded(
            answer, [item for item in sources if item != source]
        )
    assert _citation_records(answer.rsplit("Section:", 1)[0] + "Section: ") is None


def test_empty_retrieval_refusal_uses_exact_none_source_line(monkeypatch):
    monkeypatch.setattr(tools.pipeline, "run", lambda query, strategy, top_k: [])
    retrieval = tools.rag_search.invoke({"query": "Uncovered topic"})
    answer = (
        "I could not verify this in the local knowledge base.\n"
        f"Sources: {_NO_SOURCES}\n\n{_QA_DISCLAIMER}"
    )

    class FixedModel:
        def __init__(self):
            self.responses = iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "rag_search",
                                "args": {"query": "Uncovered topic"},
                                "id": "call-empty-retrieval",
                            }
                        ],
                    ),
                    AIMessage(content=answer),
                ]
            )

        def with_retry(self, **kwargs):
            return self

        def invoke(self, messages):
            return next(self.responses)

    monkeypatch.setattr(nodes, "qa_llm", FixedModel())

    agent_result = _run_qa_agent(monkeypatch, nodes.qa_worker, "Uncovered topic")

    assert retrieval == "No results found."
    assert agent_result["answer"] == answer
    assert _citations_are_grounded(
        agent_result["answer"], _retrieved_sources(retrieval), allow_no_sources=True
    )


def _worker_with_search(answer, tool_output, *, extra_messages=()):
    class Worker:
        def invoke(self, state, config):
            return {
                "messages": [
                    *state["messages"],
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "rag_search",
                                "args": {"query": "bonds"},
                                "id": "search-1",
                            }
                        ],
                    ),
                    ToolMessage(content=tool_output, tool_call_id="search-1"),
                    *extra_messages,
                    AIMessage(content=answer),
                ]
            }

    return Worker()


@pytest.mark.parametrize(
    "source_block",
    [
        "**Sources:** Document: wrong; Chunk: sample:00001; Pages: 1-3; Section: wrong",
        "**Sources:**\n- Document: sample\n- Chunk: sample:00001\n"
        "- Pages: 2-2\n- Section: Fixed Income > Bonds",
    ],
)
def test_qa_normalizes_formatted_sources_from_retrieved_metadata(
    monkeypatch, source_block
):
    monkeypatch.setattr(
        tools.pipeline, "run", lambda query, strategy, top_k: [_retrieval_result()]
    )
    retrieval = tools.rag_search.invoke({"query": "bonds"})
    answer = f"A bond is a debt instrument.\n{source_block}\n{_QA_DISCLAIMER}"
    worker = _worker_with_search(answer, retrieval)

    result = _run_qa_agent(monkeypatch, worker)

    assert result["answer"] == (
        "A bond is a debt instrument.\n"
        "Sources: Document: sample; Chunk: sample:00001; Pages: 2-2; "
        f"Section: Fixed Income > Bonds\n\n{_QA_DISCLAIMER}"
    )
    assert _citations_are_grounded(result["answer"], _retrieved_sources(retrieval))


@pytest.mark.parametrize(
    ("source_block", "recovered"),
    [
        ("Sources: Document: sample; Pages: 2-2", True),
        ("**Sources:**\n- Document: sample\n- Section: Fixed Income > Bonds", True),
        ("Sources: Document: other; Pages: 2-2", False),
        ("Sources: Document: sample; Pages: 12-2", False),
        ("Sources: Document: sample", False),
        (
            "Sources: Document: sample; Document: other; Pages: 2-2",
            False,
        ),
    ],
)
def test_qa_recovers_citations_only_from_matching_document_and_pages_or_section(
    monkeypatch, source_block, recovered
):
    monkeypatch.setattr(
        tools.pipeline, "run", lambda query, strategy, top_k: [_retrieval_result()]
    )
    retrieval = tools.rag_search.invoke({"query": "bonds"})
    answer = f"A bond is a debt instrument.\n{source_block}\n{_QA_DISCLAIMER}"
    result = _run_qa_agent(monkeypatch, _worker_with_search(answer, retrieval))

    if recovered:
        assert result["answer"] == (
            "A bond is a debt instrument.\n"
            "Sources: Document: sample; Chunk: sample:00001; Pages: 2-2; "
            f"Section: Fixed Income > Bonds\n\n{_QA_DISCLAIMER}"
        )
    else:
        assert result["answer"] == (
            "I could not verify this in the local knowledge base.\n"
            f"Sources: {_NO_SOURCES}\n\n{_QA_DISCLAIMER}"
        )


def test_qa_preserves_valid_answer_and_message_content(monkeypatch):
    monkeypatch.setattr(
        tools.pipeline, "run", lambda query, strategy, top_k: [_retrieval_result()]
    )
    retrieval = tools.rag_search.invoke({"query": "bonds"})
    answer = (
        "A bond is a debt instrument.\n"
        "Sources: Document: sample; Chunk: sample:00001; Pages: 2-2; "
        f"Section: Fixed Income > Bonds\n\n{_QA_DISCLAIMER}"
    )
    worker = _worker_with_search(answer, retrieval)
    monkeypatch.setattr(nodes, "trim_messages", lambda messages, **_: list(messages))
    monkeypatch.setattr(nodes, "qa_worker", worker)

    result = nodes.qa_agent(
        WorkerInput(user_query="Explain a bond.", task_description="Explain.", qa_messages=[])
    ).update

    assert result["agent_results"][0]["answer"] == answer
    assert result["qa_messages"][-1].content == answer


def test_qa_missing_sources_uses_matched_chunks_or_honest_refusal(monkeypatch):
    monkeypatch.setattr(
        tools.pipeline, "run", lambda query, strategy, top_k: [_retrieval_result()]
    )
    retrieval = tools.rag_search.invoke({"query": "bonds"})
    matched_answer = f"Bond evidence: sample:00001.\n{_QA_DISCLAIMER}"
    matched = _run_qa_agent(monkeypatch, _worker_with_search(matched_answer, retrieval))
    assert _citations_are_grounded(matched["answer"], _retrieved_sources(retrieval))

    unsupported_answer = f"The tax rate is 12.5%.\n{_QA_DISCLAIMER}"
    unsupported = _run_qa_agent(
        monkeypatch, _worker_with_search(unsupported_answer, retrieval)
    )
    assert unsupported["answer"] == (
        "I could not verify this in the local knowledge base.\n"
        f"Sources: {_NO_SOURCES}\n\n{_QA_DISCLAIMER}"
    )


def test_qa_missing_sources_preserves_out_of_corpus_refusal(monkeypatch):
    answer = (
        "The local knowledge base does not cover those tax details.\n"
        f"{_QA_DISCLAIMER}"
    )
    result = _run_qa_agent(monkeypatch, _worker_with_search(answer, "No results found."))

    assert result["answer"] == (
        "The local knowledge base does not cover those tax details.\n"
        f"Sources: {_NO_SOURCES}\n\n{_QA_DISCLAIMER}"
    )


def test_qa_does_not_use_other_tools_as_citation_evidence(monkeypatch):
    monkeypatch.setattr(
        tools.pipeline, "run", lambda query, strategy, top_k: [_retrieval_result()]
    )
    retrieval = tools.rag_search.invoke({"query": "bonds"})
    fake_other_tool = ToolMessage(content=retrieval, tool_call_id="other-1", name="other")
    answer = (
        "A bond is a debt instrument.\n"
        "Sources: Document: sample; Chunk: sample:00001; Pages: 2-2; "
        f"Section: Fixed Income > Bonds\n{_QA_DISCLAIMER}"
    )
    worker = _worker_with_search(answer, "No results found.", extra_messages=[fake_other_tool])

    result = _run_qa_agent(monkeypatch, worker)

    assert result["answer"] == (
        "I could not verify this in the local knowledge base.\n"
        f"Sources: {_NO_SOURCES}\n\n{_QA_DISCLAIMER}"
    )


def test_qa_does_not_use_previous_turn_as_citation_evidence(monkeypatch):
    monkeypatch.setattr(
        tools.pipeline, "run", lambda query, strategy, top_k: [_retrieval_result()]
    )
    retrieval = tools.rag_search.invoke({"query": "bonds"})
    previous_history = [
        HumanMessage(content="Previous question"),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "rag_search", "args": {"query": "old"}, "id": "old-search"}
            ],
        ),
        ToolMessage(content=retrieval, tool_call_id="old-search"),
    ]
    answer = (
        "A bond is a debt instrument.\n"
        "Sources: Document: sample; Chunk: sample:00001; Pages: 2-2; "
        f"Section: Fixed Income > Bonds\n{_QA_DISCLAIMER}"
    )
    monkeypatch.setattr(nodes, "trim_messages", lambda messages, **_: list(messages))
    monkeypatch.setattr(
        nodes, "qa_worker", _worker_with_search(answer, "No results found.")
    )

    result = nodes.qa_agent(
        WorkerInput(
            user_query="Explain a bond.",
            task_description="Explain.",
            qa_messages=previous_history,
        )
    )

    assert result.update["agent_results"][0]["answer"] == (
        "I could not verify this in the local knowledge base.\n"
        f"Sources: {_NO_SOURCES}\n\n{_QA_DISCLAIMER}"
    )


def test_qa_keeps_retrieval_error_explicit(monkeypatch):
    answer = "Retrieval error: Backend unavailable."

    result = _run_qa_agent(
        monkeypatch, _worker_with_search(answer, "Retrieval error: Backend unavailable.")
    )

    assert result["answer"] == answer


def test_qa_does_not_emit_invented_citations_after_retrieval_error(monkeypatch):
    answer = (
        "A bond is a debt instrument.\n"
        "Sources: Document: invented; Chunk: invented:1; Pages: 1-1; Section: bonds\n"
        f"{_QA_DISCLAIMER}"
    )
    result = _run_qa_agent(
        monkeypatch, _worker_with_search(answer, "Retrieval error: Backend unavailable.")
    )

    assert result["answer"] == (
        "The local knowledge base search failed, so I could not verify this answer.\n\n"
        f"{_QA_DISCLAIMER}"
    )


def test_qa_without_a_search_does_not_emit_an_invented_citation(monkeypatch):
    class Worker:
        def invoke(self, state, config):
            return {
                "messages": [
                    *state["messages"],
                    AIMessage(content="Sources: Document: invented; Chunk: invented:1"),
                ]
            }

    result = _run_qa_agent(monkeypatch, Worker())

    assert result["answer"] == (
        "I could not verify this in the local knowledge base.\n"
        f"Sources: {_NO_SOURCES}\n\n{_QA_DISCLAIMER}"
    )


def test_qa_prompt_requests_grounded_refusals_and_exact_citations():
    assert config.QA_PROMPT_VERSION == "qa-v7"
    assert "Total Expense Ratio (TER)" not in nodes.QA_PROMPT
    assert "ELSS is an equity tax-saving fund with a 3-year lock-in" not in nodes.QA_PROMPT
    assert "Sources: None (not covered in local knowledge base)" in nodes.QA_PROMPT
    assert (
        "Sources: Document: <document_id>; Chunk: <chunk_id>; "
        "Pages: <page_start>-<page_end>; Section: <section>"
    ) in nodes.QA_PROMPT
    assert _QA_DISCLAIMER in nodes.QA_PROMPT


def test_qa_prompt_forbids_unretrieved_tax_figures():
    assert (
        "Never mention any tax rates, exemptions, or percentages from "
        "pretraining memory"
    ) in nodes.QA_PROMPT
    assert (
        'Do not state figures such as "10% tax", "₹1 lakh", or "12.5%" '
        'unless literally present in `rag_search` results.'
    ) in nodes.QA_PROMPT
    assert (
        "only when there is no relevant evidence, end the educational content with exactly "
        "`Sources: None (not covered in local knowledge base)`."
    ) in nodes.QA_PROMPT


def test_qa_prompt_cites_retrieved_concepts_when_refusing_personal_advice():
    prompt = nodes.QA_PROMPT
    assert "context is only partial" not in prompt
    assert "personalised allocation or investment advice" in prompt
    assert "emergency funds, ELSS lock-in or risk" in prompt
    assert "refuse personalised advice, explain the supported concepts" in prompt
    assert "cite the retrieved Document, Chunk, Pages, and Section" in prompt
    assert (
        "Never emit `Sources: None (not covered in local knowledge base)` "
        "when relevant chunks were retrieved"
    ) in prompt
    assert "only when there is no relevant evidence" in prompt


def test_qa_agent_uses_circuit_breaker_fallback_on_graph_recursion(monkeypatch):
    class FailingWorker:
        def invoke(self, state, config):
            raise GraphRecursionError("recursion limit reached")

    result = _run_qa_agent(monkeypatch, FailingWorker())

    assert result["answer"] == (
        "I could not complete the search because the tool-call limit was reached."
    )


def test_rag_search_retrieval_error_is_explicit_in_tool_result(monkeypatch):
    def fail_retrieval(query, strategy, top_k):
        raise tools.pipeline.PipelineError("Backend unavailable.")

    monkeypatch.setattr(tools.pipeline, "run", fail_retrieval)
    monkeypatch.setitem(nodes.tools_by_name, "rag_search", tools.rag_search)
    tool_response = tools.rag_search.invoke({"query": "Explain a bond."})
    tool_messages = nodes.qa_tools(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "rag_search",
                            "args": {"query": "Explain a bond."},
                            "id": "call-retrieval-error",
                        }
                    ],
                )
            ]
        }
    )["messages"]

    assert tool_response == "Retrieval error: Backend unavailable."
    assert len(tool_messages) == 1
    assert tool_messages[0].content == tool_response


@pytest.mark.parametrize(
    "disclaimer",
    [_QA_DISCLAIMER, config.EDUCATIONAL_DISCLAIMER],
)
def test_qa_disclaimer_compliance_accepts_both_supported_forms(disclaimer):
    assert _has_educational_disclaimer(f"Educational answer.\n{disclaimer}")


def test_qa_disclaimer_compliance_rejects_missing_disclaimer():
    assert not _has_educational_disclaimer("Educational answer without a disclaimer.")
