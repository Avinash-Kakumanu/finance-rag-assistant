from types import SimpleNamespace

import pytest
from llama_index.core.schema import NodeWithScore, TextNode

from src.config import (
    CHUNKS_DIR,
    HYBRID_CANDIDATE_MULTIPLIER,
    HYBRID_MIN_CANDIDATES,
    RRF_K,
)
from src.indexing import hybrid_retriever
from src.indexing.sparse_indexer import SparseSearchResult
from src.schemas import ChunkingResult


def _chunk_with_id(template, chunk_id):
    return template.model_copy(
        update={"chunk_id": chunk_id, "document_id": chunk_id.split(":")[0]}
    )


def _dense_hit(chunk_id, score=0.5):
    return NodeWithScore(
        node=TextNode(
            id_=chunk_id,
            text=chunk_id,
            metadata={"chunk_id": chunk_id},
        ),
        score=score,
    )


def _configure_retrievers(monkeypatch, chunks, dense_results, sparse_results):
    monkeypatch.setattr(hybrid_retriever, "_load_dense_index", lambda: object())
    monkeypatch.setattr(
        hybrid_retriever,
        "load_chunks",
        lambda: SimpleNamespace(chunks=chunks),
    )
    monkeypatch.setattr(
        hybrid_retriever,
        "query_dense_index",
        lambda index, query, top_k: dense_results,
    )
    monkeypatch.setattr(
        hybrid_retriever,
        "query_sparse_index",
        lambda query, top_k: sparse_results,
    )


def test_fuses_real_chunk_and_deduplicates_by_canonical_id(monkeypatch):
    sample_file = sorted(CHUNKS_DIR.glob("*-chunks.json"))[0]
    document = ChunkingResult.model_validate_json(
        sample_file.read_text(encoding="utf-8")
    )
    target_chunk, other_chunk = document.chunks[:2]
    dense_node = TextNode(
        id_=target_chunk.chunk_id,
        text=target_chunk.content,
        metadata={"chunk_id": target_chunk.chunk_id},
    )
    dense_results = [
        NodeWithScore(node=dense_node, score=0.9),
        NodeWithScore(node=dense_node, score=0.8),
        NodeWithScore(
            node=TextNode(
                id_=other_chunk.chunk_id,
                text=other_chunk.content,
                metadata={"chunk_id": other_chunk.chunk_id},
            ),
            score=0.7,
        ),
    ]
    sparse_results = [
        SparseSearchResult(chunk=target_chunk, score=4.0),
        SparseSearchResult(chunk=other_chunk, score=3.0),
    ]
    calls = []
    monkeypatch.setattr(hybrid_retriever, "_load_dense_index", lambda: object())
    monkeypatch.setattr(
        hybrid_retriever,
        "query_dense_index",
        lambda index, query, top_k: calls.append("dense") or dense_results,
    )
    monkeypatch.setattr(
        hybrid_retriever,
        "query_sparse_index",
        lambda query, top_k: calls.append("sparse") or sparse_results,
    )

    results = hybrid_retriever.retrieve_hybrid(target_chunk.content, top_k=3)

    assert calls == ["dense", "sparse"]
    assert results[0].chunk_id == target_chunk.chunk_id
    assert results[0].document_id == target_chunk.document_id
    assert results[0].content == target_chunk.content
    assert results[0].metadata["section_path"] == target_chunk.section_path
    assert results[0].score == pytest.approx(2 / (RRF_K + 1))
    assert [result.chunk_id for result in results].count(target_chunk.chunk_id) == 1


@pytest.mark.parametrize(
    ("top_k", "expected_candidate_k"),
    [
        (2, HYBRID_MIN_CANDIDATES),
        (7, 7 * HYBRID_CANDIDATE_MULTIPLIER),
    ],
)
def test_overfetches_configured_candidate_count(
    monkeypatch, top_k, expected_candidate_k
):
    received = {}

    def query_dense(index, query, top_k):
        received["dense"] = top_k
        return []

    def query_sparse(query, top_k):
        received["sparse"] = top_k
        return []

    monkeypatch.setattr(hybrid_retriever, "_load_dense_index", lambda: object())
    monkeypatch.setattr(
        hybrid_retriever,
        "load_chunks",
        lambda: SimpleNamespace(chunks=[]),
    )
    monkeypatch.setattr(hybrid_retriever, "query_dense_index", query_dense)
    monkeypatch.setattr(hybrid_retriever, "query_sparse_index", query_sparse)

    hybrid_retriever.retrieve_hybrid("sample query", top_k=top_k)

    assert received == {
        "dense": expected_candidate_k,
        "sparse": expected_candidate_k,
    }


def test_dense_rank_breaks_equal_rrf_score_before_chunk_id(monkeypatch):
    template = ChunkingResult.model_validate_json(
        sorted(CHUNKS_DIR.glob("*-chunks.json"))[0].read_text(encoding="utf-8")
    ).chunks[0]
    dense_chunk = _chunk_with_id(template, "z-doc:001")
    sparse_chunk = _chunk_with_id(template, "a-doc:001")
    _configure_retrievers(
        monkeypatch,
        [dense_chunk, sparse_chunk],
        [_dense_hit(dense_chunk.chunk_id)],
        [SparseSearchResult(chunk=sparse_chunk, score=1.0)],
    )

    results = hybrid_retriever.retrieve_hybrid("sample query", top_k=2)

    assert [result.chunk_id for result in results] == [
        "z-doc:001",
        "a-doc:001",
    ]


def test_candidate_ranked_sixth_to_tenth_is_promoted_when_both_retrievers_find_it(
    monkeypatch,
):
    template = ChunkingResult.model_validate_json(
        sorted(CHUNKS_DIR.glob("*-chunks.json"))[0].read_text(encoding="utf-8")
    ).chunks[0]
    dense_only = [
        _chunk_with_id(template, f"dense:{index:03}") for index in range(1, 7)
    ]
    sparse_only = [
        _chunk_with_id(template, f"sparse:{index:03}") for index in range(1, 7)
    ]
    shared = _chunk_with_id(template, "shared:001")
    chunks = [*dense_only, *sparse_only, shared]
    _configure_retrievers(
        monkeypatch,
        chunks,
        [
            *(_dense_hit(chunk.chunk_id) for chunk in dense_only),
            _dense_hit(shared.chunk_id),
        ],
        [
            *(SparseSearchResult(chunk=chunk, score=1.0) for chunk in sparse_only),
            SparseSearchResult(chunk=shared, score=1.0),
        ],
    )

    results = hybrid_retriever.retrieve_hybrid("sample query", top_k=1)

    assert [result.chunk_id for result in results] == ["shared:001"]


def test_returns_no_more_than_requested_top_k(monkeypatch):
    template = ChunkingResult.model_validate_json(
        sorted(CHUNKS_DIR.glob("*-chunks.json"))[0].read_text(encoding="utf-8")
    ).chunks[0]
    chunks = [_chunk_with_id(template, f"doc:{index:03}") for index in range(1, 5)]
    _configure_retrievers(
        monkeypatch,
        chunks,
        [_dense_hit(chunk.chunk_id) for chunk in chunks],
        [
            SparseSearchResult(chunk=chunk, score=1.0)
            for chunk in reversed(chunks)
        ],
    )

    results = hybrid_retriever.retrieve_hybrid("sample query", top_k=2)

    assert len(results) == 2
