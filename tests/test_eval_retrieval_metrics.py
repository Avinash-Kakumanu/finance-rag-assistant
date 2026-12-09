import csv
import json
import logging
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from src import config
from src.evals import eval_retrieval_metrics as evaluator


def test_compute_metrics_preserves_legacy_chunk_id_only_queries():
    metrics = evaluator.compute_metrics(
        ["other", "gold", "gold"],
        ["gold"],
        k=5,
    )

    assert metrics == {
        "precision_at_k": pytest.approx(0.2),
        "recall_at_k": 1.0,
        "f1_at_k": pytest.approx(1 / 3),
        "map_at_k": 0.5,
        "mrr_at_k": 0.5,
    }


def test_page_and_section_overlap_handles_rechunked_chunks_and_bounds_recall():
    reference = evaluator.EvalReference(
        document_id="sample-document",
        chunk_ids=["old-chunk"],
        sections=["Parent > Topic"],
        page_start=10,
        page_end=11,
    )
    results = [
        SimpleNamespace(
            chunk_id="split-a",
            document_id="sample-document",
            page_start=10,
            page_end=10,
            section_path=["Parent", "Topic", "First half"],
        ),
        SimpleNamespace(
            chunk_id="split-b",
            document_id="sample-document",
            page_start=11,
            page_end=11,
            section_path=["Parent", "Topic", "Second half"],
        ),
        SimpleNamespace(
            chunk_id="wrong-section",
            document_id="sample-document",
            page_start=10,
            page_end=10,
            section_path=["Parent", "Other topic"],
        ),
        SimpleNamespace(
            chunk_id="wrong-document",
            document_id="another-document",
            page_start=10,
            page_end=10,
            section_path=["Parent", "Topic"],
        ),
    ]

    metrics = evaluator.compute_metrics(
        [result.chunk_id for result in results],
        ["old-chunk"],
        k=5,
        references=[reference],
        retrieved_results=results,
    )

    assert metrics["recall_at_k"] == 1.0
    assert metrics["precision_at_k"] == pytest.approx(0.2)
    assert all(0.0 <= value <= 1.0 for value in metrics.values())
    assert evaluator._sections_overlap(
        ["Parent", "Topic", "Subsection"],
        ["Topic"],
    )


def test_count_embedding_tokens_uses_configured_tiktoken_encoding(monkeypatch):
    encoding = SimpleNamespace(encode=lambda text: text.split())
    requested_encodings = []
    tiktoken = ModuleType("tiktoken")

    def get_encoding(name):
        requested_encodings.append(name)
        return encoding

    tiktoken.get_encoding = get_encoding
    monkeypatch.setitem(sys.modules, "tiktoken", tiktoken)
    monkeypatch.setattr(config, "EMBEDDING_TOKENIZER_ENCODING", "test_encoding")

    assert evaluator._count_embedding_tokens(["one two", "three"]) == 3
    assert requested_encodings == ["test_encoding"]


def test_count_embedding_tokens_uses_fallback_without_tiktoken(monkeypatch):
    monkeypatch.setitem(sys.modules, "tiktoken", None)

    assert evaluator._count_embedding_tokens(["", "1234", "123456789"]) == 4
    assert evaluator._count_embedding_tokens([]) == 0


def test_estimate_embedding_cost_uses_configured_rate(monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_COST_PER_1M_TOKENS", 0.02)

    assert evaluator._estimate_embedding_cost(250_000) == pytest.approx(0.005)


def test_evaluate_records_tokens_only_for_dense_backed_strategy_calls(
    monkeypatch,
    tmp_path,
    caplog,
):
    queries = [
        evaluator.EvalQuery(
            query_id="q1",
            query="sample query",
            query_type="factual",
            gold_chunk_ids=["gold"],
        )
    ]
    monkeypatch.setattr(evaluator, "load_queries", lambda: queries)
    monkeypatch.setattr(evaluator, "RESULTS_PATH", tmp_path / "metrics.csv")
    monkeypatch.setattr(evaluator, "_count_embedding_tokens", lambda texts: 100)
    monkeypatch.setattr(config, "EMBEDDING_COST_PER_1M_TOKENS", 0.02)

    def fake_retrieve(query, top_k, strategy):
        return [
            SimpleNamespace(chunk_id=f"chunk_{index:02}")
            for index in range(1, top_k + 1)
        ]

    monkeypatch.setattr(
        evaluator.unified_retriever,
        "retrieve",
        fake_retrieve,
    )
    caplog.set_level(logging.INFO, logger=evaluator.__name__)

    output_path = evaluator.evaluate()

    with output_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    strategy_summaries = {
        row["strategy"]: row
        for row in rows
        if row["row_type"] == "summary" and row["k"] == ""
    }
    query_rows = [row for row in rows if row["row_type"] == "query"]
    dense_query_rows = {
        int(row["k"]): row for row in query_rows if row["strategy"] == "dense"
    }

    assert strategy_summaries["dense"]["embedding_tokens"] == "100"
    assert strategy_summaries["hybrid"]["embedding_tokens"] == "100"
    assert strategy_summaries["parent_child"]["embedding_tokens"] == "100"
    assert strategy_summaries["tree"]["embedding_tokens"] == "100"
    assert strategy_summaries["sparse"]["embedding_tokens"] == "0"
    assert strategy_summaries["dense"]["embedding_cost_usd"] == "0.000002"
    assert strategy_summaries["sparse"]["embedding_cost_usd"] == "0.000000"
    assert all(
        row["embedding_tokens"] == ""
        for row in query_rows
    )
    assert dense_query_rows[1]["retrieved_chunk_ids"] == "chunk_01"
    assert dense_query_rows[3]["retrieved_chunk_ids"] == (
        "chunk_01|chunk_02|chunk_03"
    )
    assert dense_query_rows[10]["retrieved_chunk_ids"] == "|".join(
        f"chunk_{index:02}" for index in range(1, 11)
    )
    assert all(
        row["retrieved_chunk_ids"] == ""
        for row in rows
        if row["row_type"] == "summary"
    )
    assert "400 embedding input tokens" in caplog.text
    assert "estimated embedding cost: $0.000008" in caplog.text


def test_evaluate_writes_by_type_summaries(monkeypatch, tmp_path):
    queries = [
        evaluator.EvalQuery(
            query_id="factual-1",
            query="What is a budget?",
            query_type="factual",
            gold_chunk_ids=["factual-gold"],
        ),
        evaluator.EvalQuery(
            query_id="numerical-1",
            query="What is the total?",
            query_type="numerical",
            gold_chunk_ids=["numerical-gold"],
        ),
    ]
    monkeypatch.setattr(evaluator, "load_queries", lambda: queries)
    monkeypatch.setattr(evaluator, "RESULTS_PATH", tmp_path / "metrics.csv")
    monkeypatch.setattr(evaluator, "_count_embedding_tokens", lambda texts: 0)

    def fake_retrieve(query, top_k, strategy):
        chunk_id = (
            "factual-gold"
            if query == "What is a budget?"
            else "numerical-gold"
        )
        return [SimpleNamespace(chunk_id=chunk_id)]

    monkeypatch.setattr(
        evaluator.unified_retriever,
        "retrieve",
        fake_retrieve,
    )

    output_path = evaluator.evaluate()
    with output_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    by_type = [
        row
        for row in rows
        if row["row_type"] == "summary"
        and row["query_type"] in {"factual", "numerical"}
        and row["k"]
    ]
    all_summaries = [
        row
        for row in rows
        if row["row_type"] == "summary"
        and row["query_type"] == "all"
        and row["k"]
    ]
    assert len(by_type) == 2 * len(evaluator.STRATEGIES) * len(evaluator.K_VALUES)
    assert len(all_summaries) == len(evaluator.STRATEGIES) * len(evaluator.K_VALUES)
    assert {row["query_type"] for row in by_type} == {"factual", "numerical"}
    assert all(row["query_count"] == "1" for row in by_type)
    assert all(float(row["recall_at_k"]) == 1.0 for row in by_type)


def test_load_queries_validates_all_21_references_against_chunks():
    chunk_files = sorted(config.CHUNKS_DIR.glob("*-chunks.json"))
    assert len(chunk_files) == 25

    chunk_index = {}
    for chunk_file in chunk_files:
        document = json.loads(chunk_file.read_text(encoding="utf-8"))
        for chunk in document["chunks"]:
            chunk_index[chunk["chunk_id"]] = chunk

    records = [
        json.loads(line)
        for line in config.EVAL_QUERIES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    queries = evaluator.load_queries(config.EVAL_QUERIES_PATH)

    assert len(records) == len(queries) == 21
    assert len({record["query_id"] for record in records}) == 21
    assert {
        record["query_type"] for record in records[-7:]
    } == {
        "factual",
        "numerical",
        "procedural",
        "contextual",
        "comparative",
        "multi-section",
        "cross-document",
    }
    assert all(query.references for query in queries)
    new_query_ids = {record["query_id"] for record in records[-7:]}

    for record in records:
        assert set(record) == {
            "query_id",
            "query",
            "query_type",
            "topic",
            "reference_answer",
            "references",
            "validation",
        }
        assert record["reference_answer"].strip()
        assert record["validation"] == {
            "answerable": True,
            "evidence_sufficient": True,
            "answer_supported": True,
            "duplicate": False,
        }
        for reference in record["references"]:
            assert set(reference) == {
                "document_id",
                "source_pdf",
                "chunk_ids",
                "sections",
                "page_start",
                "page_end",
            }
            referenced_chunks = [
                chunk_index[chunk_id] for chunk_id in reference["chunk_ids"]
            ]
            assert referenced_chunks
            assert all(
                chunk["document_id"] == reference["document_id"]
                for chunk in referenced_chunks
            ), (record["query_id"], reference, referenced_chunks)
            if record["query_id"] in new_query_ids:
                assert all(
                    Path(chunk["source_pdf"]).name == Path(reference["source_pdf"]).name
                    for chunk in referenced_chunks
                )
                assert all(
                    reference["page_start"] <= chunk["page_start"]
                    and chunk["page_end"] <= reference["page_end"]
                    for chunk in referenced_chunks
                )
                available_paths = [
                    [
                        " ".join(component.casefold().split())
                        for component in chunk["section_path"]
                    ]
                    for chunk in referenced_chunks
                ]
                for section in reference["sections"]:
                    section_components = [
                        " ".join(component.casefold().split())
                        for component in section.split(">")
                    ]
                    assert any(
                        any(
                            path[start : start + len(section_components)]
                            == section_components
                            for start in range(
                                len(path) - len(section_components) + 1
                            )
                        )
                        for path in available_paths
                    ), (record["query_id"], reference, available_paths)
