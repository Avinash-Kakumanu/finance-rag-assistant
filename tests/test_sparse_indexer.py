import json

from src.config import CHUNKS_DIR
from src.indexing import sparse_indexer
from src.schemas import ChunkingResult


class FakeSparseEncoder:
    def __init__(self, target_text: str):
        self._target_text = target_text

    def encode(self, text: str) -> dict[int, float]:
        return {101: 1.0} if text == self._target_text else {202: 1.0}

    def encode_many(self, texts: list[str]) -> list[dict[int, float]]:
        return [self.encode(text) for text in texts]


def test_indexes_real_chunks_and_queries_the_expected_id(tmp_path, monkeypatch):
    sample_files = sorted(CHUNKS_DIR.glob("*-chunks.json"))
    sample_file = sample_files[0]
    canonical = ChunkingResult.model_validate_json(
        sample_file.read_text(encoding="utf-8")
    )
    expected_count = sum(
        ChunkingResult.model_validate_json(path.read_text(encoding="utf-8")).chunk_count
        for path in sample_files
    )
    target_chunk = canonical.chunks[-1]
    index_path = tmp_path / "sparse.json"
    monkeypatch.setattr(sparse_indexer, "SPARSE_INDEX_PATH", index_path)
    monkeypatch.setattr(
        sparse_indexer,
        "_load_splade_encoder",
        lambda: FakeSparseEncoder(target_chunk.content),
    )

    indexed_count = sparse_indexer.build_sparse_index()
    results = sparse_indexer.query_sparse_index(target_chunk.content)
    persisted_index = json.loads(index_path.read_text(encoding="utf-8"))

    assert indexed_count == expected_count
    assert len(persisted_index["entries"]) == expected_count
    assert "content" not in persisted_index["entries"][0]
    assert results
    assert results[0].chunk.chunk_id == target_chunk.chunk_id
    assert results[0].chunk.document_id == target_chunk.document_id


def test_splade_encoder_batches_and_ignores_padding():
    from types import SimpleNamespace

    import pytest
    import torch

    batches = []

    def tokenizer(texts, **kwargs):
        batches.append(texts)
        return {"attention_mask": torch.tensor([[1, 0]] * len(texts))}

    class Model:
        def __call__(self, attention_mask):
            return SimpleNamespace(logits=torch.tensor([[[0.0, 2.0], [5.0, 5.0]]] * len(attention_mask)))

    encoder = sparse_indexer._SpladeEncoder(tokenizer, Model(), torch)
    result = encoder.encode_many(["a", "b", "c"])
    assert [len(batch) for batch in batches] == [2, 1]
    assert all(list(row) == [1] and row[1] == pytest.approx(torch.log1p(torch.tensor(2.0)).item()) for row in result)
    assert encoder.encode("a") == result[0]


def test_splade_model_falls_back_from_local_cache_without_network(monkeypatch):
    from types import SimpleNamespace

    import transformers

    calls = []

    def tokenizer(*args, **kwargs):
        calls.append(("tokenizer", kwargs))
        if kwargs.get("local_files_only"):
            raise OSError("not cached")
        return object()

    model = SimpleNamespace(eval=lambda: calls.append(("eval", {})))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer)
    monkeypatch.setattr(transformers.AutoModelForMaskedLM, "from_pretrained", lambda *args, **kwargs: model)
    sparse_indexer._load_splade_encoder.cache_clear()
    try:
        assert isinstance(sparse_indexer._load_splade_encoder(), sparse_indexer._SpladeEncoder)
        assert calls == [("tokenizer", {"local_files_only": True}), ("tokenizer", {}), ("eval", {})]
    finally:
        sparse_indexer._load_splade_encoder.cache_clear()


def test_sparse_index_rejects_invalid_query_and_mismatched_vectors(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import pytest

    with pytest.raises(sparse_indexer.SparseIndexingError, match="empty"):
        sparse_indexer.query_sparse_index(" ")
    with pytest.raises(sparse_indexer.SparseIndexingError, match="top_k"):
        sparse_indexer.query_sparse_index("query", top_k=0)
    monkeypatch.setattr(sparse_indexer, "load_chunks", lambda: SimpleNamespace(chunks=[SimpleNamespace(content="text")]))
    monkeypatch.setattr(sparse_indexer, "_load_splade_encoder", lambda: SimpleNamespace(encode_many=lambda texts: []))
    monkeypatch.setattr(sparse_indexer, "SPARSE_INDEX_PATH", tmp_path / "index.json")
    with pytest.raises(sparse_indexer.SparseIndexingError, match="different number"):
        sparse_indexer.build_sparse_index()
    assert not sparse_indexer.SPARSE_INDEX_PATH.exists()
