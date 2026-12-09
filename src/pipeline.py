import logging

from src.config import (
    DENSE_TOP_K,
    HYBRID_TOP_K,
    PARENT_CHILD_TOP_K,
    SPARSE_TOP_K,
    TREE_TOP_K,
    RAG_DOCUMENT_CATEGORIES,
)
from src.indexing import unified_retriever
from src.indexing.unified_retriever import PipelineError, RetrievalResult

logger = logging.getLogger(__name__)

_DEFAULT_TOP_K = {
    "dense": DENSE_TOP_K,
    "sparse": SPARSE_TOP_K,
    "hybrid": HYBRID_TOP_K,
    "parent_child": PARENT_CHILD_TOP_K,
    "tree": TREE_TOP_K,
}


def run(
    query: str,
    strategy: str,
    top_k: int | None = None,
    category: str | None = None,
) -> list[RetrievalResult]:
    """Validate pipeline inputs and delegate retrieval to the unified adapter."""
    if not query.strip():
        raise PipelineError("Query must not be empty.")
    if strategy not in _DEFAULT_TOP_K:
        raise PipelineError(f"Unsupported retrieval strategy '{strategy}'.")
    if top_k is not None and top_k < 1:
        raise PipelineError("top_k must be at least 1.")
    if category is not None and category not in RAG_DOCUMENT_CATEGORIES:
        raise PipelineError(f"Unsupported document category '{category}'.")

    resolved_top_k = _DEFAULT_TOP_K[strategy] if top_k is None else top_k
    logger.debug(
        "Routing retrieval query to strategy '%s' with top_k=%d.",
        strategy,
        resolved_top_k,
    )
    if category is None:
        return unified_retriever.retrieve(query, top_k=resolved_top_k, strategy=strategy)
    return unified_retriever.retrieve(
        query, top_k=resolved_top_k, strategy=strategy, category=category
    )
