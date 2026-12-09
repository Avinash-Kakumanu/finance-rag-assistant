from llama_index.core.schema import NodeRelationship, NodeWithScore, TextNode

from src.config import CHUNKS_DIR
from src.indexing import parent_child
from src.indexing.indexer import IndexingResult
from src.schemas import ChunkingResult


def test_retrieves_real_child_with_its_parent_context(monkeypatch):
    sample_file = sorted(CHUNKS_DIR.glob("*-chunks.json"))[0]
    document = ChunkingResult.model_validate_json(
        sample_file.read_text(encoding="utf-8")
    )
    target_chunk = next(chunk for chunk in document.chunks if chunk.section_path)
    monkeypatch.setattr(
        parent_child,
        "load_chunks",
        lambda: IndexingResult(documents=[document], chunks=document.chunks),
    )
    monkeypatch.setattr(parent_child, "_load_dense_index", lambda: object())
    monkeypatch.setattr(
        parent_child,
        "query_dense_index",
        lambda index, query, top_k: [
            NodeWithScore(
                node=TextNode(
                    id_=target_chunk.chunk_id,
                    text=target_chunk.content,
                    metadata={"chunk_id": target_chunk.chunk_id},
                ),
                score=0.9,
            )
        ],
    )

    index = parent_child.build_parent_child_index()
    results = parent_child.retrieve_parent_child(index, target_chunk.content)

    assert results
    assert results[0].chunk.chunk_id == target_chunk.chunk_id
    assert results[0].parent_context == target_chunk.section_path
    child_node = index.nodes_by_id[target_chunk.chunk_id]
    assert NodeRelationship.PARENT in child_node.relationships
