import json
import logging
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

from llama_index.core import VectorStoreIndex
from llama_index.core.schema import (
    NodeRelationship,
    NodeWithScore,
    RelatedNodeInfo,
    TextNode,
)
from src.config import (
    PARENT_CHILD_TOP_K,
)
from src.indexing import hybrid_retriever
from src.indexing.indexer import IndexingResult, load_chunks, query_dense_index
from src.indexing.sparse_indexer import _canonical_chunks, _chunks_signature
from src.schemas import Chunk

logger = logging.getLogger(__name__)


class ParentChildError(RuntimeError):
    """Raised when parent-child indexing or retrieval fails."""


@dataclass
class ParentChildIndex:
    dense_index: VectorStoreIndex
    nodes_by_id: dict[str, TextNode]
    chunks_by_id: dict[str, Chunk]


@dataclass
class ParentChildResult:
    chunk: Chunk
    parent_context: list[str]
    score: float


def _load_dense_index() -> VectorStoreIndex:
    try:
        return hybrid_retriever._load_dense_index()
    except Exception as error:
        logger.exception("Failed to load the persistent dense index for child retrieval.")
        raise ParentChildError(
            f"Failed to load the persistent dense index: {error}"
        ) from error


def _connect(parent: TextNode, child: TextNode) -> None:
    parent_children = parent.relationships.get(NodeRelationship.CHILD, [])
    if not isinstance(parent_children, list):
        parent_children = [parent_children]
    parent.relationships[NodeRelationship.CHILD] = [
        *parent_children,
        RelatedNodeInfo(node_id=child.node_id),
    ]
    child.relationships[NodeRelationship.PARENT] = RelatedNodeInfo(
        node_id=parent.node_id
    )


def build_parent_child_index() -> ParentChildIndex:
    """Build in-memory LlamaIndex relationships over canonical chunks."""
    try:
        chunks, _ = _canonical_chunks(load_chunks)
        if not chunks:
            raise ParentChildError("Cannot build parent-child relationships without chunks.")
        dense_index = _load_dense_index()
        return _build_cached_parent_child_index(
            _chunks_signature(), load_chunks, dense_index
        )
    except ParentChildError:
        raise
    except Exception as error:
        logger.exception("Failed to build parent-child relationships.")
        raise ParentChildError(
            f"Failed to build parent-child relationships: {error}"
        ) from error


@lru_cache(maxsize=4)
def _build_cached_parent_child_index(
    signature: tuple[str, tuple[tuple[str, int, int, int, int], ...]],
    loader: Callable[[], IndexingResult],
    dense_index: VectorStoreIndex,
) -> ParentChildIndex:
    chunks, chunks_by_id = _canonical_chunks(loader)
    if not chunks:
        raise ParentChildError("Cannot build parent-child relationships without chunks.")

    nodes_by_id: dict[str, TextNode] = {}
    section_nodes: dict[tuple[str, tuple[str, ...]], TextNode] = {}
    document_nodes: dict[str, TextNode] = {}

    for chunk in chunks:
        document_node = document_nodes.get(chunk.document_id)
        if document_node is None:
            document_node = TextNode(
                id_=f"document:{chunk.document_id}",
                text=chunk.document_id,
                metadata={"document_id": chunk.document_id, "node_type": "document"},
            )
            document_nodes[chunk.document_id] = document_node
            nodes_by_id[document_node.node_id] = document_node

        parent_node = document_node
        section_prefix: list[str] = []
        for heading in chunk.section_path:
            section_prefix.append(heading)
            key = (chunk.document_id, tuple(section_prefix))
            section_node = section_nodes.get(key)
            if section_node is None:
                section_node = TextNode(
                    id_=(
                        f"section:{chunk.document_id}:"
                        f"{json.dumps(section_prefix, ensure_ascii=False)}"
                    ),
                    text=heading,
                    metadata={
                        "document_id": chunk.document_id,
                        "node_type": "section",
                        "section_path": list(section_prefix),
                    },
                )
                _connect(parent_node, section_node)
                section_nodes[key] = section_node
                nodes_by_id[section_node.node_id] = section_node
            parent_node = section_node

        child_node = TextNode(
            id_=chunk.chunk_id,
            text=chunk.content,
            metadata=chunk.model_dump(mode="json", exclude={"content"}),
        )
        _connect(parent_node, child_node)
        nodes_by_id[child_node.node_id] = child_node

    return ParentChildIndex(
        dense_index=dense_index,
        nodes_by_id=nodes_by_id,
        chunks_by_id=chunks_by_id,
    )


def _resolve_parent_context(
    child_node: TextNode,
    nodes_by_id: dict[str, TextNode],
) -> list[str]:
    context: list[str] = []
    relationship = child_node.relationships.get(NodeRelationship.PARENT)
    while relationship is not None:
        parent_node = nodes_by_id.get(relationship.node_id)
        if parent_node is None:
            raise ParentChildError(
                f"Missing parent node '{relationship.node_id}' for child "
                f"'{child_node.node_id}'."
            )
        if parent_node.metadata.get("node_type") == "section":
            context.append(parent_node.text)
        relationship = parent_node.relationships.get(NodeRelationship.PARENT)
    return list(reversed(context))


def retrieve_parent_child(
    index: ParentChildIndex,
    query: str,
    top_k: int = PARENT_CHILD_TOP_K,
) -> list[ParentChildResult]:
    """Retrieve child chunks, then resolve their section-parent context."""
    if not query.strip():
        raise ParentChildError("Parent-child query must not be empty.")
    if top_k < 1:
        raise ParentChildError("top_k must be at least 1.")

    started_at = time.perf_counter()
    try:
        child_hits: list[NodeWithScore] = query_dense_index(
            index.dense_index, query, top_k=top_k
        )
        results: list[ParentChildResult] = []
        seen_chunk_ids: set[str] = set()
        for hit in child_hits:
            chunk_id = hit.node.metadata.get("chunk_id", hit.node.node_id)
            if chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)
            chunk = index.chunks_by_id.get(chunk_id)
            child_node = index.nodes_by_id.get(chunk_id)
            if chunk is None or child_node is None:
                raise ParentChildError(
                    f"Retrieved child '{chunk_id}' is not in the canonical chunk set."
                )
            results.append(
                ParentChildResult(
                    chunk=chunk,
                    parent_context=_resolve_parent_context(child_node, index.nodes_by_id),
                    score=float(hit.score or 0.0),
                )
            )
    except ParentChildError:
        raise
    except Exception as error:
        logger.exception("Parent-child retrieval failed.")
        raise ParentChildError(f"Parent-child retrieval failed: {error}") from error

    logger.info(
        "Parent-child retrieval returned %d results in %.3f seconds.",
        len(results),
        time.perf_counter() - started_at,
    )
    return results
