import json
from types import SimpleNamespace

import pytest

from src import config
from src import pipeline


@pytest.mark.parametrize(
    ("strategy", "default_top_k"),
    [
        ("dense", config.DENSE_TOP_K),
        ("sparse", config.SPARSE_TOP_K),
        ("hybrid", config.HYBRID_TOP_K),
        ("parent_child", config.PARENT_CHILD_TOP_K),
        ("tree", config.TREE_TOP_K),
    ],
)
def test_none_top_k_uses_strategy_default(monkeypatch, strategy, default_top_k):
    calls = []
    expected_results = [object()]

    def fake_retrieve(query, top_k, strategy):
        calls.append((query, top_k, strategy))
        return expected_results

    monkeypatch.setattr(pipeline.unified_retriever, "retrieve", fake_retrieve)

    results = pipeline.run("sample query", strategy)

    assert calls == [("sample query", default_top_k, strategy)]
    assert results is expected_results


def test_explicit_top_k_is_passed_through(monkeypatch):
    calls = []
    expected_results = [object()]

    def fake_retrieve(query, top_k, strategy):
        calls.append((query, top_k, strategy))
        return expected_results

    monkeypatch.setattr(pipeline.unified_retriever, "retrieve", fake_retrieve)

    results = pipeline.run("sample query", "hybrid", top_k=3)

    assert calls == [("sample query", 3, "hybrid")]
    assert results is expected_results


def test_invalid_strategy_raises_pipeline_error():
    with pytest.raises(pipeline.PipelineError, match="Unsupported"):
        pipeline.run("sample query", "unknown")


@pytest.mark.parametrize("query", ["", " ", "\t\n"])
def test_empty_query_raises_pipeline_error(query):
    with pytest.raises(pipeline.PipelineError, match="Query must not be empty"):
        pipeline.run(query, "dense")


@pytest.mark.parametrize("top_k", [0, -1])
def test_nonpositive_top_k_raises_pipeline_error(top_k):
    with pytest.raises(pipeline.PipelineError, match="top_k must be at least 1"):
        pipeline.run("sample query", "dense", top_k=top_k)


def test_category_passes_through_and_invalid_category_is_rejected(monkeypatch):
    calls = []
    monkeypatch.setattr(
        pipeline.unified_retriever,
        "retrieve",
        lambda query, top_k, strategy, category=None: calls.append(category) or [],
    )
    assert pipeline.run("query", "dense", category="mutual_funds_etfs") == []
    assert pipeline.run("query", "dense", category=None) == []
    assert calls == ["mutual_funds_etfs", None]
    with pytest.raises(pipeline.PipelineError, match="Unsupported document category"):
        pipeline.run("query", "dense", category="invalid")


def test_category_overfetch_fills_results_and_empty_category(monkeypatch):
    from src.indexing import unified_retriever
    from src.schemas import ChunkingResult

    path = next(config.CHUNKS_DIR.glob("*-chunks.json"))
    template = ChunkingResult.model_validate_json(path.read_text()).chunks[0]
    chunks = [
        template.model_copy(update={"chunk_id": f"other:{i}", "document_id": "other"})
        for i in range(20)
    ]
    chunks += [
        template.model_copy(update={
            "chunk_id": f"fund:{i}", "document_id": "mutual-funds-for-beginners"
        })
        for i in range(2)
    ]
    calls = []
    monkeypatch.setattr(unified_retriever, "load_chunks", lambda: SimpleNamespace(chunks=chunks))

    def candidates(query, top_k, strategy):
        calls.append(top_k)
        return [unified_retriever._Candidate(c.chunk_id, 1.0) for c in chunks[:top_k]]

    monkeypatch.setattr(unified_retriever, "_retrieve_candidates", candidates)
    results = unified_retriever.retrieve("funds", 2, "dense", category="mutual_funds_etfs")
    assert [result.chunk_id for result in results] == ["fund:0", "fund:1"]
    assert calls[0] == 2 * config.HYBRID_CANDIDATE_MULTIPLIER
    assert calls[-1] == len(chunks)
    assert all(a < b for a, b in zip(calls, calls[1:]))
    assert unified_retriever.retrieve("funds", 2, "dense", category="ipo_rights") == []
    with pytest.raises(pipeline.PipelineError, match="Unsupported document category"):
        unified_retriever.retrieve("funds", 2, "dense", category="invalid")


def test_categories_cover_the_corpus_once():
    ids = {path.name.removesuffix("-chunks.json") for path in config.CHUNKS_DIR.glob("*-chunks.json")}
    assigned = [item for group in config.RAG_DOCUMENT_CATEGORIES.values() for item in group]
    assert set(assigned) == ids
    assert len(assigned) == len(set(assigned))


def test_cached_chunks_are_isolated_by_directory_and_file_changes(tmp_path, monkeypatch):
    from src.indexing import indexer, sparse_indexer

    sample = next(config.CHUNKS_DIR.glob("*-chunks.json"))
    first_dir, second_dir = tmp_path / "first", tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    first, second = first_dir / sample.name, second_dir / sample.name
    first.write_bytes(sample.read_bytes())
    second.write_bytes(sample.read_bytes())
    monkeypatch.setattr(indexer, "CHUNKS_DIR", first_dir)
    first_chunks, first_map = sparse_indexer._canonical_chunks(indexer.load_chunks)
    assert sparse_indexer._canonical_chunks(indexer.load_chunks)[1] is first_map
    monkeypatch.setattr(indexer, "CHUNKS_DIR", second_dir)
    _, second_map = sparse_indexer._canonical_chunks(indexer.load_chunks)
    assert second_map is not first_map
    data = json.loads(second.read_text())
    data["chunks"][0]["content"] = "Updated content"
    second.write_text(json.dumps(data))
    changed_chunks, changed_map = sparse_indexer._canonical_chunks(indexer.load_chunks)
    assert changed_map is not second_map
    assert changed_chunks[0].content == "Updated content"
    assert first_chunks[0].content != "Updated content"


def test_cached_sparse_and_tree_files_are_path_and_mtime_sensitive(tmp_path, monkeypatch):
    from src.indexing import sparse_indexer, tree_indexer

    first, second = tmp_path / "first.json", tmp_path / "second.json"
    first.write_text('{"model":"first","entries":[]}')
    second.write_text('{"model":"second","entries":[]}')
    assert sparse_indexer._cached_sparse_payload(sparse_indexer._file_signature(first))["model"] == "first"
    assert sparse_indexer._cached_sparse_payload(sparse_indexer._file_signature(second))["model"] == "second"
    first.write_text('{"model":"updated","entries":[]}')
    assert sparse_indexer._cached_sparse_payload(sparse_indexer._file_signature(first))["model"] == "updated"

    first.write_text('{"roots":[],"nodes":[]}')
    second.write_text('{"roots":[],"nodes":[]}')
    monkeypatch.setattr(tree_indexer, "TREE_RELATIONSHIPS_PATH", first)
    first_tree = tree_indexer._load_tree_index()
    assert tree_indexer._load_tree_index() is first_tree
    monkeypatch.setattr(tree_indexer, "TREE_RELATIONSHIPS_PATH", second)
    old_second_tree = tree_indexer._load_tree_index()
    assert old_second_tree is not first_tree
    second.write_text('{"roots":[],"nodes":[], "updated": true}')
    second_tree = tree_indexer._load_tree_index()
    assert second_tree is not old_second_tree
    assert tree_indexer._load_tree_index() is second_tree


def test_dense_cache_uses_resolved_path_and_mtime(tmp_path, monkeypatch):
    from src.indexing import hybrid_retriever

    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "chroma.sqlite3").write_text("first")
    (second / "chroma.sqlite3").write_text("second")
    calls = []

    def client(path):
        calls.append(path)
        return SimpleNamespace(get_collection=lambda name: object())

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(hybrid_retriever.chromadb, "PersistentClient", client)
    monkeypatch.setattr(hybrid_retriever, "ChromaVectorStore", lambda **kwargs: object())
    monkeypatch.setattr(hybrid_retriever, "OpenAIEmbedding", lambda **kwargs: object())
    monkeypatch.setattr(
        hybrid_retriever,
        "VectorStoreIndex",
        SimpleNamespace(from_vector_store=lambda **kwargs: object()),
    )
    monkeypatch.setattr(hybrid_retriever, "CHROMA_PERSIST_DIR", first)
    first_index = hybrid_retriever._load_dense_index()
    assert hybrid_retriever._load_dense_index() is first_index
    monkeypatch.setattr(hybrid_retriever, "CHROMA_PERSIST_DIR", second)
    second_index = hybrid_retriever._load_dense_index()
    assert second_index is not first_index
    (second / "chroma.sqlite3").write_text("updated")
    assert hybrid_retriever._load_dense_index() is not second_index
    assert calls == [str(first.resolve()), str(second.resolve()), str(second.resolve())]


@pytest.mark.parametrize("missing", [None, "tokenizer", "model"])
def test_splade_loads_locally_before_falling_back(monkeypatch, missing):
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    from src.indexing import sparse_indexer

    calls = []

    def load(kind):
        def fake(model_name, **kwargs):
            local = kwargs.get("local_files_only", False)
            calls.append((kind, local))
            if local and kind == missing:
                raise OSError("Local model files missing")
            return SimpleNamespace(eval=lambda: None)
        return fake

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load("tokenizer"))
    monkeypatch.setattr(AutoModelForMaskedLM, "from_pretrained", load("model"))
    sparse_indexer._load_splade_encoder.cache_clear()
    try:
        sparse_indexer._load_splade_encoder()
    finally:
        sparse_indexer._load_splade_encoder.cache_clear()
    assert calls[0] == ("tokenizer", True)
    if missing is None:
        assert calls == [("tokenizer", True), ("model", True)]
    else:
        assert calls[-2:] == [("tokenizer", False), ("model", False)]
