import json

from llama_index.core.schema import NodeWithScore, TextNode

from src.config import CHUNKS_DIR
from src.indexing import tree_indexer
from src.indexing.indexer import IndexingResult
from src.schemas import ChunkingResult


def test_builds_variable_depth_tree_and_retrieves_canonical_chunk(
    tmp_path,
    monkeypatch,
):
    sample_file = sorted(CHUNKS_DIR.glob("*-chunks.json"))[0]
    document = ChunkingResult.model_validate_json(
        sample_file.read_text(encoding="utf-8")
    )
    target_chunk = max(document.chunks, key=lambda chunk: len(chunk.section_path))
    tree_path = tmp_path / "tree.json"
    dense_hit = NodeWithScore(
        node=TextNode(
            id_=target_chunk.chunk_id,
            text=target_chunk.content,
            metadata={"chunk_id": target_chunk.chunk_id},
        ),
        score=0.91,
    )
    monkeypatch.setattr(
        tree_indexer,
        "load_chunks",
        lambda: IndexingResult(documents=[document], chunks=document.chunks),
    )
    monkeypatch.setattr(tree_indexer, "TREE_RELATIONSHIPS_PATH", tree_path)
    monkeypatch.setattr(
        tree_indexer.hybrid_retriever,
        "_load_dense_index",
        lambda: object(),
    )
    monkeypatch.setattr(
        tree_indexer,
        "query_dense_index",
        lambda index, query, top_k: [dense_hit],
    )

    tree_indexer.build_tree_index()
    persisted_tree = json.loads(tree_path.read_text(encoding="utf-8"))
    chunk_nodes = [
        node for node in persisted_tree["nodes"] if node["node_type"] == "chunk_ref"
    ]
    results = tree_indexer.retrieve_tree(target_chunk.content, top_k=1)

    assert len({node["depth"] for node in chunk_nodes}) > 1
    assert all(
        {
            "node_id",
            "parent_id",
            "child_ids",
            "depth",
            "node_type",
            "canonical_chunk_ids",
        }.issubset(node)
        for node in persisted_tree["nodes"]
    )
    assert all("content" not in node for node in persisted_tree["nodes"])
    assert results
    assert results[0].chunk.chunk_id == target_chunk.chunk_id
    assert results[0].chunk.document_id == target_chunk.document_id
    assert results[0].chunk.section_path == target_chunk.section_path
    assert results[0].score == 0.91
    assert results[0].parent_context == target_chunk.section_path
    assert results[0].matched_node_id == f"chunk:{target_chunk.chunk_id}"

    monkeypatch.setattr(tree_indexer, "TREE_MAX_DEPTH", 0)
    assert tree_indexer.retrieve_tree(target_chunk.content, top_k=1) == []
