import logging
from dataclasses import dataclass, field
from typing import Any

from llama_index.core.schema import NodeWithScore

from src.config import HYBRID_CANDIDATE_MULTIPLIER, RAG_DOCUMENT_CATEGORIES
from src.indexing import hybrid_retriever, parent_child, tree_indexer
from src.indexing.indexer import load_chunks, query_dense_index
from src.indexing.sparse_indexer import SparseSearchResult, _canonical_chunks, query_sparse_index

logger = logging.getLogger(__name__)


class UnifiedRetrievalError(RuntimeError):
    """Raised when unified retrieval or result normalization fails."""


class PipelineError(ValueError):
    """Raised when pipeline input is invalid."""


@dataclass
class RetrievalResult:
    chunk_id: str
    document_id: str
    text: str
    score: float
    retrieval_strategy: str
    page_start: int
    page_end: int
    section_path: list[str]
    metadata: dict[str, Any]


@dataclass
class _Candidate:
    chunk_id: str
    score: float
    details: dict[str, Any] = field(default_factory=dict)


def _retrieve_candidates(
    query: str,
    top_k: int,
    strategy: str,
) -> list[_Candidate]:
    if strategy == "dense":
        index = hybrid_retriever._load_dense_index()
        hits: list[NodeWithScore] = query_dense_index(index, query, top_k=top_k)
        return [
            _Candidate(
                chunk_id=hit.node.metadata.get("chunk_id", hit.node.node_id),
                score=float(hit.score or 0.0),
            )
            for hit in hits
        ]

    if strategy == "sparse":
        hits: list[SparseSearchResult] = query_sparse_index(query, top_k=top_k)
        return [
            _Candidate(chunk_id=hit.chunk.chunk_id, score=float(hit.score))
            for hit in hits
        ]

    if strategy == "hybrid":
        hits = hybrid_retriever.retrieve_hybrid(query, top_k=top_k)
        return [
            _Candidate(chunk_id=hit.chunk_id, score=float(hit.score))
            for hit in hits
        ]

    if strategy == "parent_child":
        index = parent_child.build_parent_child_index()
        hits = parent_child.retrieve_parent_child(index, query, top_k=top_k)
        return [
            _Candidate(
                chunk_id=hit.chunk.chunk_id,
                score=float(hit.score),
                details={"parent_context": hit.parent_context},
            )
            for hit in hits
        ]

    index_hits = tree_indexer.retrieve_tree(query, top_k=top_k)
    return [
        _Candidate(
            chunk_id=hit.chunk.chunk_id,
            score=float(hit.score),
            details={"matched_node_id": hit.matched_node_id},
        )
        for hit in index_hits
    ]


def retrieve(
    query: str, top_k: int, strategy: str, category: str | None = None,
) -> list[RetrievalResult]:
    """Retrieve through one strategy and normalize results to canonical chunks."""
    if not query.strip():
        raise UnifiedRetrievalError("Retrieval query must not be empty.")
    if top_k < 1:
        raise UnifiedRetrievalError("top_k must be at least 1.")
    if strategy not in {"dense", "sparse", "hybrid", "parent_child", "tree"}:
        raise UnifiedRetrievalError(f"Unsupported retrieval strategy '{strategy}'.")
    if category is not None and category not in RAG_DOCUMENT_CATEGORIES:
        raise PipelineError(f"Unsupported document category '{category}'.")

    try:
        chunks, canonical_chunks = _canonical_chunks(load_chunks)
        if len(canonical_chunks) != len(chunks):
            raise UnifiedRetrievalError("Canonical chunks contain duplicate chunk_ids.")

        allowed = RAG_DOCUMENT_CATEGORIES[category] if category is not None else None
        if allowed is not None and not any(chunk.document_id in allowed for chunk in chunks):
            return []
        candidate_k = (
            top_k if allowed is None
            else min(len(chunks), max(top_k, top_k * HYBRID_CANDIDATE_MULTIPLIER))
        )
        while True:
            candidates = _retrieve_candidates(query, candidate_k, strategy)
            if allowed is None:
                break
            matching_ids = {
                candidate.chunk_id for candidate in candidates
                if candidate.chunk_id in canonical_chunks
                and canonical_chunks[candidate.chunk_id].document_id in allowed
            }
            if len(matching_ids) >= top_k or candidate_k >= len(chunks):
                break
            candidate_k = min(len(chunks), candidate_k * 2)
        results: list[RetrievalResult] = []
        seen_chunk_ids: set[str] = set()
        for rank, candidate in enumerate(candidates, start=1):
            if candidate.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(candidate.chunk_id)
            chunk = canonical_chunks.get(candidate.chunk_id)
            if chunk is None:
                raise UnifiedRetrievalError(
                    f"Strategy '{strategy}' returned unknown canonical "
                    f"chunk_id '{candidate.chunk_id}'."
                )
            if allowed is not None and chunk.document_id not in allowed:
                continue

            metadata = chunk.model_dump(mode="json", exclude={"content"})
            metadata["retrieval_rank"] = rank
            metadata.update(candidate.details)
            results.append(
                RetrievalResult(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    text=chunk.content,
                    score=candidate.score,
                    retrieval_strategy=strategy,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    section_path=chunk.section_path,
                    metadata=metadata,
                )
            )
            if len(results) == top_k:
                break
    except UnifiedRetrievalError:
        raise
    except Exception as error:
        logger.exception("Unified retrieval failed for strategy '%s'.", strategy)
        raise UnifiedRetrievalError(
            f"Unified retrieval failed for strategy '{strategy}': {error}"
        ) from error

    return results
