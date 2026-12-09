import json
import logging
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from llama_index.core.schema import NodeRelationship, NodeWithScore, RelatedNodeInfo, TextNode

from src.config import TREE_MAX_DEPTH, TREE_RELATIONSHIPS_PATH, TREE_TOP_K
from src.indexing import hybrid_retriever
from src.indexing.indexer import load_chunks, query_dense_index
from src.indexing.sparse_indexer import _canonical_chunks, _file_signature
from src.schemas import Chunk

logger = logging.getLogger(__name__)


class TreeIndexingError(RuntimeError):
    """Raised when tree construction, persistence, or retrieval fails."""


@dataclass
class TreeIndex:
    roots: list[str]
    nodes_by_id: dict[str, TextNode]


@dataclass
class TreeSearchResult:
    chunk: Chunk
    score: float
    matched_node_id: str
    parent_context: list[str]


def _connect(parent: TextNode, child: TextNode) -> None:
    existing_children = parent.relationships.get(NodeRelationship.CHILD, [])
    if not isinstance(existing_children, list):
        existing_children = [existing_children]
    parent.relationships[NodeRelationship.CHILD] = [
        *existing_children,
        RelatedNodeInfo(node_id=child.node_id),
    ]
    child.relationships[NodeRelationship.PARENT] = RelatedNodeInfo(
        node_id=parent.node_id
    )


def _node_children(node: TextNode) -> list[str]:
    children = node.relationships.get(NodeRelationship.CHILD, [])
    if not isinstance(children, list):
        children = [children]
    return [child.node_id for child in children]


def _serialize_tree(index: TreeIndex) -> dict[str, Any]:
    serialized_nodes = []
    for node in index.nodes_by_id.values():
        parent = node.relationships.get(NodeRelationship.PARENT)
        serialized_nodes.append(
            {
                "node_id": node.node_id,
                "parent_id": parent.node_id if parent else None,
                "child_ids": _node_children(node),
                "depth": node.metadata["depth"],
                "node_type": node.metadata["node_type"],
                "canonical_chunk_ids": node.metadata["canonical_chunk_ids"],
                "label": node.text,
                "section_path": node.metadata["section_path"],
                "section_path_details": node.metadata["section_path_details"],
            }
        )
    return {"roots": index.roots, "nodes": serialized_nodes}


def build_tree_index() -> TreeIndex:
    """Build a variable-depth LlamaIndex relationship tree and persist it as JSON."""
    try:
        chunks = load_chunks().chunks
        if not chunks:
            raise TreeIndexingError("Cannot build a tree without canonical chunks.")

        nodes_by_id: dict[str, TextNode] = {}
        roots: list[str] = []
        section_nodes: dict[tuple[str, tuple[tuple[str, int | None], ...]], TextNode] = {}
        documents_seen: set[str] = set()
        chunk_ids: set[str] = set()

        for chunk in chunks:
            if chunk.chunk_id in chunk_ids:
                raise TreeIndexingError(
                    f"Duplicate canonical chunk_id '{chunk.chunk_id}' in source JSON."
                )
            chunk_ids.add(chunk.chunk_id)

            if chunk.document_id not in documents_seen:
                document_node = TextNode(
                    id_=f"document:{chunk.document_id}",
                    text=chunk.document_id,
                    metadata={
                        "depth": 0,
                        "node_type": "document",
                        "canonical_chunk_ids": [],
                        "section_path": [],
                        "section_path_details": [],
                    },
                )
                nodes_by_id[document_node.node_id] = document_node
                roots.append(document_node.node_id)
                documents_seen.add(chunk.document_id)
            else:
                document_node = nodes_by_id[f"document:{chunk.document_id}"]

            parent_node = document_node
            section_path: list[str] = []
            section_details: list[dict[str, Any]] = []
            for depth, heading in enumerate(chunk.section_path, start=1):
                detail = (
                    chunk.section_path_details[depth - 1].model_dump(mode="json")
                    if depth <= len(chunk.section_path_details)
                    and chunk.section_path_details[depth - 1].heading == heading
                    else {"heading": heading, "original_level": None}
                )
                section_path.append(heading)
                section_details.append(detail)
                signature = tuple(
                    (item["heading"], item["original_level"])
                    for item in section_details
                )
                key = (chunk.document_id, signature)
                section_node = section_nodes.get(key)
                if section_node is None:
                    section_node = TextNode(
                        id_=(
                            f"section:{chunk.document_id}:"
                            f"{json.dumps(section_details, ensure_ascii=False)}"
                        ),
                        text=heading,
                        metadata={
                            "depth": depth,
                            "node_type": "section",
                            "canonical_chunk_ids": [],
                            "section_path": list(section_path),
                            "section_path_details": list(section_details),
                        },
                    )
                    _connect(parent_node, section_node)
                    section_nodes[key] = section_node
                    nodes_by_id[section_node.node_id] = section_node
                parent_node = section_node

            chunk_node = TextNode(
                id_=f"chunk:{chunk.chunk_id}",
                text=chunk.chunk_id,
                metadata={
                    "depth": len(chunk.section_path) + 1,
                    "node_type": "chunk_ref",
                    "canonical_chunk_ids": [chunk.chunk_id],
                    "section_path": list(chunk.section_path),
                    "section_path_details": [
                        detail.model_dump(mode="json")
                        for detail in chunk.section_path_details
                    ],
                },
            )
            _connect(parent_node, chunk_node)
            nodes_by_id[chunk_node.node_id] = chunk_node

        index = TreeIndex(roots=roots, nodes_by_id=nodes_by_id)
        TREE_RELATIONSHIPS_PATH.parent.mkdir(parents=True, exist_ok=True)
        TREE_RELATIONSHIPS_PATH.write_text(
            json.dumps(_serialize_tree(index), ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
    except TreeIndexingError:
        raise
    except Exception as error:
        logger.exception("Failed to build or persist the tree index.")
        raise TreeIndexingError(f"Failed to build or persist the tree index: {error}") from error

    logger.info(
        "Persisted a tree with %d nodes and %d canonical chunks to %s.",
        len(index.nodes_by_id),
        len(chunk_ids),
        TREE_RELATIONSHIPS_PATH,
    )
    return index


def _load_tree_index() -> TreeIndex:
    try:
        return _cached_tree_index(_file_signature(TREE_RELATIONSHIPS_PATH))
    except TreeIndexingError:
        raise
    except Exception as error:
        logger.exception("Failed to load the persisted tree index.")
        raise TreeIndexingError(f"Failed to load the persisted tree index: {error}") from error


@lru_cache(maxsize=4)
def _cached_tree_index(signature: tuple[str, int, int, int, int]) -> TreeIndex:
    payload = json.loads(Path(signature[0]).read_text(encoding="utf-8"))
    records = payload["nodes"]
    nodes_by_id: dict[str, TextNode] = {}
    for record in records:
        node_id = record["node_id"]
        if node_id in nodes_by_id:
            raise TreeIndexingError(f"Duplicate tree node_id '{node_id}'.")
        nodes_by_id[node_id] = TextNode(
            id_=node_id,
            text=record["label"],
            metadata={
                "depth": record["depth"],
                "node_type": record["node_type"],
                "canonical_chunk_ids": record["canonical_chunk_ids"],
                "section_path": record["section_path"],
                "section_path_details": record["section_path_details"],
            },
        )

    for record in records:
        parent_id = record["parent_id"]
        if parent_id is not None:
            parent = nodes_by_id.get(parent_id)
            child = nodes_by_id[record["node_id"]]
            if parent is None:
                raise TreeIndexingError(
                    f"Tree node '{record['node_id']}' references missing parent "
                    f"'{parent_id}'."
                )
            _connect(parent, child)

    for record in records:
        if record["child_ids"] != _node_children(nodes_by_id[record["node_id"]]):
            raise TreeIndexingError(
                f"Tree node '{record['node_id']}' has inconsistent child references."
            )

    roots = payload["roots"]
    if any(root_id not in nodes_by_id for root_id in roots):
        raise TreeIndexingError("Tree index references a missing root node.")
    logger.info("Loaded existing tree index with %d nodes from %s.", len(nodes_by_id), TREE_RELATIONSHIPS_PATH)
    return TreeIndex(roots=roots, nodes_by_id=nodes_by_id)


def _chunk_reference_nodes(index: TreeIndex) -> dict[str, TextNode]:
    chunk_nodes: dict[str, TextNode] = {}
    for node in index.nodes_by_id.values():
        if node.metadata["node_type"] != "chunk_ref":
            continue
        for chunk_id in node.metadata["canonical_chunk_ids"]:
            if chunk_id in chunk_nodes:
                raise TreeIndexingError(
                    f"Tree contains duplicate references to canonical chunk_id "
                    f"'{chunk_id}'."
                )
            chunk_nodes[chunk_id] = node
    return chunk_nodes


def _resolve_parent_context(
    node: TextNode,
    nodes_by_id: dict[str, TextNode],
) -> list[str]:
    context: list[str] = []
    relationship = node.relationships.get(NodeRelationship.PARENT)
    while relationship is not None:
        parent = nodes_by_id.get(relationship.node_id)
        if parent is None:
            raise TreeIndexingError(
                f"Missing parent node '{relationship.node_id}' for tree node "
                f"'{node.node_id}'."
            )
        if parent.metadata["node_type"] == "section":
            context.append(parent.text)
        relationship = parent.relationships.get(NodeRelationship.PARENT)
    return list(reversed(context))


def retrieve_tree(
    query: str,
    top_k: int = TREE_TOP_K,
) -> list[TreeSearchResult]:
    """Retrieve dense candidates and expand their hierarchical tree context."""
    if not query.strip():
        raise TreeIndexingError("Tree query must not be empty.")
    if top_k < 1:
        raise TreeIndexingError("top_k must be at least 1.")

    started_at = time.perf_counter()
    try:
        dense_index = hybrid_retriever._load_dense_index()
        dense_hits: list[NodeWithScore] = query_dense_index(
            dense_index, query, top_k=top_k
        )
        index = _load_tree_index()
        _, canonical_chunks = _canonical_chunks(load_chunks)
        chunk_nodes = _chunk_reference_nodes(index)
        results: list[TreeSearchResult] = []
        seen_chunk_ids: set[str] = set()
        for hit in dense_hits:
            chunk_id = hit.node.metadata.get("chunk_id", hit.node.node_id)
            if chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)

            chunk = canonical_chunks.get(chunk_id)
            if chunk is None:
                raise TreeIndexingError(
                    f"Dense retrieval returned unknown canonical chunk_id '{chunk_id}'."
                )
            chunk_node = chunk_nodes.get(chunk_id)
            if chunk_node is None:
                raise TreeIndexingError(
                    f"Tree has no reference for canonical chunk_id '{chunk_id}'."
                )
            if (
                TREE_MAX_DEPTH is not None
                and chunk_node.metadata["depth"] > TREE_MAX_DEPTH
            ):
                continue

            results.append(
                TreeSearchResult(
                    chunk=chunk,
                    score=float(hit.score or 0.0),
                    matched_node_id=chunk_node.node_id,
                    parent_context=_resolve_parent_context(
                        chunk_node,
                        index.nodes_by_id,
                    ),
                )
            )
            if len(results) == top_k:
                break
    except TreeIndexingError:
        raise
    except Exception as error:
        logger.exception("Tree retrieval failed.")
        raise TreeIndexingError(f"Tree retrieval failed: {error}") from error

    logger.info(
        "Tree traversal returned %d results in %.3f seconds.",
        len(results),
        time.perf_counter() - started_at,
    )
    return results
