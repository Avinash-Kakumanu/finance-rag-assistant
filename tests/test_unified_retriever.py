from llama_index.core.schema import NodeWithScore, TextNode

from src.config import CHUNKS_DIR
from src.indexing import unified_retriever
from src.indexing.indexer import IndexingResult
from src.indexing.sparse_indexer import SparseSearchResult
from src.schemas import ChunkingResult


def _sample_document():
    sample_file = sorted(CHUNKS_DIR.glob("*-chunks.json"))[0]
    return ChunkingResult.model_validate_json(
        sample_file.read_text(encoding="utf-8")
    )


def test_unifies_dense_results_and_deduplicates_real_chunk(monkeypatch):
    document = _sample_document()
    chunk = document.chunks[0]
    monkeypatch.setattr(
        unified_retriever,
        "load_chunks",
        lambda: IndexingResult(documents=[document], chunks=document.chunks),
    )
    monkeypatch.setattr(
        unified_retriever.hybrid_retriever,
        "_load_dense_index",
        lambda: object(),
    )
    dense_hit = NodeWithScore(
        node=TextNode(
            id_=chunk.chunk_id,
            text=chunk.content,
            metadata={"chunk_id": chunk.chunk_id},
        ),
        score=0.9,
    )
    monkeypatch.setattr(
        unified_retriever,
        "query_dense_index",
        lambda index, query, top_k: [dense_hit, dense_hit],
    )

    results = unified_retriever.retrieve(chunk.content, top_k=3, strategy="dense")

    assert len(results) == 1
    result = results[0]
    assert result.chunk_id == chunk.chunk_id
    assert result.document_id == chunk.document_id
    assert result.text == chunk.content
    assert result.page_start == chunk.page_start
    assert result.page_end == chunk.page_end
    assert result.section_path == chunk.section_path
    assert result.retrieval_strategy == "dense"
    assert result.metadata["retrieval_rank"] == 1


def test_unifies_sparse_results_for_real_sample_chunk(monkeypatch):
    document = _sample_document()
    chunk = document.chunks[-1]
    monkeypatch.setattr(
        unified_retriever,
        "load_chunks",
        lambda: IndexingResult(documents=[document], chunks=document.chunks),
    )
    monkeypatch.setattr(
        unified_retriever,
        "query_sparse_index",
        lambda query, top_k: [SparseSearchResult(chunk=chunk, score=1.25)],
    )

    results = unified_retriever.retrieve(chunk.content, top_k=2, strategy="sparse")

    assert results
    assert results[0].chunk_id == chunk.chunk_id
    assert results[0].document_id == chunk.document_id
    assert results[0].text == chunk.content
    assert results[0].retrieval_strategy == "sparse"
    assert results[0].score == 1.25
