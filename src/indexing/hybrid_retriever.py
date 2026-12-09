import logging
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import chromadb
from llama_index.core import VectorStoreIndex
from llama_index.core.schema import NodeWithScore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.config import (
    CHROMA_PERSIST_DIR,
    COLLECTION_NAME,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    HYBRID_CANDIDATE_MULTIPLIER,
    HYBRID_MIN_CANDIDATES,
    HYBRID_TOP_K,
    RRF_K,
)
from src.indexing.indexer import load_chunks, query_dense_index
from src.indexing.sparse_indexer import (
    SparseSearchResult, _canonical_chunks, _file_signature, query_sparse_index,
)
from src.schemas import Chunk

logger = logging.getLogger(__name__)


class HybridRetrievalError(RuntimeError):
    """Raised when dense/sparse retrieval or RRF fusion fails."""


@dataclass
class HybridSearchResult:
    chunk_id: str
    document_id: str
    content: str
    score: float
    metadata: dict[str, Any]


def _load_dense_index() -> VectorStoreIndex:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HybridRetrievalError("OPENAI_API_KEY is required for dense retrieval.")

    try:
        path = CHROMA_PERSIST_DIR.resolve()
        signature = _file_signature(path / "chroma.sqlite3")
        return _cached_dense_index(signature, api_key, COLLECTION_NAME, EMBEDDING_MODEL, EMBEDDING_DIMENSIONS)
    except Exception as error:
        logger.exception("Failed to load the persistent dense index.")
        raise HybridRetrievalError(
            f"Failed to load the persistent dense index: {error}"
        ) from error


@lru_cache(maxsize=4)
def _cached_dense_index(
    signature: tuple[str, int, int, int, int],
    api_key: str,
    collection_name: str,
    embedding_model_name: str,
    dimensions: int,
) -> VectorStoreIndex:
    path = Path(signature[0]).parent
    logger.info("Loading existing dense index: collection '%s' from %s.", collection_name, path)
    client = chromadb.PersistentClient(path=str(path))
    collection = client.get_collection(name=collection_name)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    embedding_model = OpenAIEmbedding(
        model=embedding_model_name,
        api_key=api_key,
        dimensions=dimensions,
    )
    return VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=embedding_model,
    )


def retrieve_hybrid(
    query: str,
    top_k: int = HYBRID_TOP_K,
) -> list[HybridSearchResult]:
    """Retrieve dense and SPLADE candidates independently, then fuse with RRF."""
    if not query.strip():
        raise HybridRetrievalError("Hybrid query must not be empty.")
    if top_k < 1:
        raise HybridRetrievalError("top_k must be at least 1.")

    started_at = time.perf_counter()
    try:
        candidate_k = max(
            top_k * HYBRID_CANDIDATE_MULTIPLIER,
            HYBRID_MIN_CANDIDATES,
        )
        dense_index = _load_dense_index()
        dense_results: list[NodeWithScore] = query_dense_index(
            dense_index, query, top_k=candidate_k
        )
        sparse_results: list[SparseSearchResult] = query_sparse_index(
            query, top_k=candidate_k
        )
        _, canonical_chunks = _canonical_chunks(load_chunks)

        fused_scores: dict[str, float] = {}
        dense_ranks: dict[str, int] = {}
        dense_scores: dict[str, float] = {}
        for rank, hit in enumerate(dense_results, start=1):
            chunk_id = hit.node.metadata.get("chunk_id", hit.node.node_id)
            if chunk_id in dense_ranks:
                continue
            if chunk_id not in canonical_chunks:
                raise HybridRetrievalError(
                    f"Retriever returned unknown canonical chunk_id '{chunk_id}'."
                )
            dense_ranks[chunk_id] = rank
            dense_scores[chunk_id] = (
                float(hit.score) if hit.score is not None else 0.0
            )
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + (
                1.0 / (RRF_K + rank)
            )

        seen_sparse: set[str] = set()
        for rank, hit in enumerate(sparse_results, start=1):
            chunk_id = hit.chunk.chunk_id
            if chunk_id in seen_sparse:
                continue
            seen_sparse.add(chunk_id)
            if chunk_id not in canonical_chunks:
                raise HybridRetrievalError(
                    f"Retriever returned unknown canonical chunk_id '{chunk_id}'."
                )
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + (
                1.0 / (RRF_K + rank)
            )

        ranked_chunks = sorted(
            fused_scores.items(),
            key=lambda item: (
                -item[1],
                dense_ranks.get(item[0], float("inf")),
                -dense_scores.get(item[0], 0.0),
                item[0],
            ),
        )[:top_k]
        results = []
        for chunk_id, score in ranked_chunks:
            chunk = canonical_chunks[chunk_id]
            results.append(
                HybridSearchResult(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    content=chunk.content,
                    score=score,
                    metadata=chunk.model_dump(mode="json", exclude={"content"}),
                )
            )
    except HybridRetrievalError:
        raise
    except Exception as error:
        logger.exception("Hybrid retrieval failed.")
        raise HybridRetrievalError(f"Hybrid retrieval failed: {error}") from error

    logger.info(
        "Hybrid retrieval returned %d results in %.3f seconds.",
        len(results),
        time.perf_counter() - started_at,
    )
    return results
