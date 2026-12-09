import json

import pytest
from llama_index.core.embeddings import MockEmbedding

from src.config import CHUNKS_DIR, DEFAULT_TOP_K, EMBEDDING_DIMENSIONS, EMBEDDING_MODEL
from src.indexing import indexer
from src.schemas import ChunkingResult


def test_loads_real_chunk_files_and_reports_summary(capsys):
    result = indexer.load_chunks()

    assert result.documents
    assert len(result.chunks) == sum(document.chunk_count for document in result.documents)
    assert "Loaded" in capsys.readouterr().out


def test_raises_clear_error_for_invalid_chunk_file(tmp_path, monkeypatch):
    invalid_file = tmp_path / "invalid-chunks.json"
    invalid_file.write_text(json.dumps({"not": "a chunking result"}), encoding="utf-8")
    monkeypatch.setattr(indexer, "CHUNKS_DIR", tmp_path)

    with pytest.raises(indexer.IndexingError, match="invalid-chunks.json"):
        indexer.load_chunks()


def test_indexes_real_chunk_and_retrieves_its_id(tmp_path, monkeypatch):
    chunk_file = sorted(CHUNKS_DIR.glob("*-chunks.json"))[0]
    document = ChunkingResult.model_validate_json(chunk_file.read_text(encoding="utf-8"))
    chunk = document.chunks[0]
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(indexer, "CHROMA_PERSIST_DIR", tmp_path / "chroma")

    def create_test_embedding(**kwargs):
        assert kwargs["api_key"] == "test-key"
        assert kwargs["model"] == EMBEDDING_MODEL
        assert kwargs["dimensions"] == EMBEDDING_DIMENSIONS
        return MockEmbedding(embed_dim=kwargs["dimensions"])

    monkeypatch.setattr(
        indexer,
        "OpenAIEmbedding",
        create_test_embedding,
    )

    index = indexer.build_dense_index(chunks=[chunk])
    results = indexer.query_dense_index(index, chunk.content, top_k=DEFAULT_TOP_K)

    assert results
    assert results[0].node.id_ == chunk.chunk_id
    assert results[0].node.metadata["chunk_id"] == chunk.chunk_id
    assert results[0].node.metadata["document_id"] == chunk.document_id
    assert results[0].node.metadata["page_start"] == chunk.page_start
    assert results[0].node.text == chunk.content
    assert json.loads(results[0].node.metadata["section_path"]) == chunk.section_path
