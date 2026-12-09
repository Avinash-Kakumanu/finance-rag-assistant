import json
import logging
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Protocol

from src.config import (
    SPARSE_TOP_K,
    SPARSE_INDEX_PATH,
    SPLADE_BATCH_SIZE,
    SPLADE_MAX_LENGTH,
    SPLADE_MODEL,
)
from src.indexing import indexer
from src.indexing.indexer import IndexingResult, load_chunks
from src.schemas import Chunk

logger = logging.getLogger(__name__)


class SparseIndexingError(RuntimeError):
    """Raised when SPLADE indexing or retrieval fails."""


class SparseEncoder(Protocol):
    def encode(self, text: str) -> dict[int, float]: ...

    def encode_many(self, texts: list[str]) -> list[dict[int, float]]: ...


@dataclass
class SparseSearchResult:
    chunk: Chunk
    score: float


def _file_signature(path: Path) -> tuple[str, int, int, int, int]:
    path = path.resolve()
    stat = path.stat()
    return str(path), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino


def _chunks_signature() -> tuple[str, tuple[tuple[str, int, int, int, int], ...]]:
    directory = indexer.CHUNKS_DIR.resolve()
    return str(directory), tuple(
        _file_signature(path) for path in sorted(directory.glob("*-chunks.json"))
    )


@lru_cache(maxsize=4)
def _cached_canonical_chunks(
    signature: tuple[str, tuple[tuple[str, int, int, int, int], ...]],
    loader: Callable[[], IndexingResult],
) -> tuple[list[Chunk], dict[str, Chunk]]:
    chunks = loader().chunks
    return chunks, {chunk.chunk_id: chunk for chunk in chunks}


def _canonical_chunks(loader: Callable[[], IndexingResult]) -> tuple[list[Chunk], dict[str, Chunk]]:
    return _cached_canonical_chunks(_chunks_signature(), loader)


@lru_cache(maxsize=4)
def _cached_sparse_payload(signature: tuple[str, int, int, int, int]) -> dict:
    return json.loads(Path(signature[0]).read_text(encoding="utf-8"))


class _SpladeEncoder:
    def __init__(self, tokenizer, model, torch):
        self._tokenizer = tokenizer
        self._model = model
        self._torch = torch

    def encode(self, text: str) -> dict[int, float]:
        return self.encode_many([text])[0]

    def encode_many(self, texts: list[str]) -> list[dict[int, float]]:
        vectors: list[dict[int, float]] = []
        for offset in range(0, len(texts), SPLADE_BATCH_SIZE):
            batch = texts[offset : offset + SPLADE_BATCH_SIZE]
            encoded = self._tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=SPLADE_MAX_LENGTH,
            )
            with self._torch.no_grad():
                logits = self._model(**encoded).logits
                weights = self._torch.log1p(self._torch.relu(logits))
                weights = weights * encoded["attention_mask"].unsqueeze(-1)
                sparse_weights = weights.max(dim=1).values

            for row in sparse_weights:
                nonzero_terms = self._torch.nonzero(row).flatten().tolist()
                vectors.append(
                    {term_id: float(row[term_id].item()) for term_id in nonzero_terms}
                )
        return vectors


@lru_cache(maxsize=1)
def _load_splade_encoder() -> SparseEncoder:
    try:
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer
    except ImportError as error:
        raise SparseIndexingError(
            "SPLADE requires the 'torch' and 'transformers' packages."
        ) from error

    try:
        try:
            tokenizer = AutoTokenizer.from_pretrained(SPLADE_MODEL, local_files_only=True)
            model = AutoModelForMaskedLM.from_pretrained(SPLADE_MODEL, local_files_only=True)
        except OSError:
            logger.info("SPLADE files are not available locally; downloading the model.")
            tokenizer = AutoTokenizer.from_pretrained(SPLADE_MODEL)
            model = AutoModelForMaskedLM.from_pretrained(SPLADE_MODEL)
        model.eval()
        return _SpladeEncoder(tokenizer, model, torch)
    except Exception as error:
        logger.exception("Failed to load SPLADE model '%s'.", SPLADE_MODEL)
        raise SparseIndexingError(
            f"Failed to load SPLADE model '{SPLADE_MODEL}': {error}"
        ) from error


def build_sparse_index() -> int:
    """Persist SPLADE vectors and canonical IDs for all configured chunk files."""
    try:
        chunks = load_chunks().chunks
        encoder = _load_splade_encoder()
        vectors = encoder.encode_many([chunk.content for chunk in chunks])
        if len(vectors) != len(chunks):
            raise SparseIndexingError(
                "SPLADE returned a different number of vectors than input chunks."
            )

        payload = {
            "model": SPLADE_MODEL,
            "entries": [
                {
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "sparse_vector": {
                        str(term_id): weight for term_id, weight in vector.items()
                    },
                }
                for chunk, vector in zip(chunks, vectors, strict=True)
            ],
        }
        SPARSE_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        SPARSE_INDEX_PATH.write_text(
            json.dumps(payload, separators=(",", ":")),
            encoding="utf-8",
        )
    except SparseIndexingError:
        raise
    except Exception as error:
        logger.exception("Failed to build SPLADE sparse index.")
        raise SparseIndexingError(f"Failed to build SPLADE sparse index: {error}") from error

    logger.info(
        "Persisted %d SPLADE vectors to %s using model %s.",
        len(chunks),
        SPARSE_INDEX_PATH,
        SPLADE_MODEL,
    )
    return len(chunks)


def query_sparse_index(
    query: str,
    top_k: int = SPARSE_TOP_K,
) -> list[SparseSearchResult]:
    """Retrieve canonical chunks by SPLADE sparse-vector inner product."""
    if not query.strip():
        raise SparseIndexingError("Sparse query must not be empty.")
    if top_k < 1:
        raise SparseIndexingError("top_k must be at least 1.")

    started_at = time.perf_counter()
    try:
        payload = _cached_sparse_payload(_file_signature(SPARSE_INDEX_PATH))
        if payload.get("model") != SPLADE_MODEL:
            raise SparseIndexingError(
                "Persisted SPLADE index model does not match configured SPLADE_MODEL."
            )
        logger.info("Loaded existing SPLADE sparse index from %s.", SPARSE_INDEX_PATH)

        _, canonical_chunks = _canonical_chunks(load_chunks)
        query_vector = _load_splade_encoder().encode(query)
        scored_results: list[SparseSearchResult] = []
        for entry in payload["entries"]:
            chunk = canonical_chunks.get(entry["chunk_id"])
            if chunk is None or chunk.document_id != entry["document_id"]:
                continue
            score = sum(
                weight * float(entry["sparse_vector"].get(str(term_id), 0.0))
                for term_id, weight in query_vector.items()
            )
            if score > 0:
                scored_results.append(SparseSearchResult(chunk=chunk, score=score))

        scored_results.sort(key=lambda result: (-result.score, result.chunk.chunk_id))
        results = scored_results[:top_k]
    except SparseIndexingError:
        raise
    except Exception as error:
        logger.exception("SPLADE sparse retrieval failed.")
        raise SparseIndexingError(f"SPLADE sparse retrieval failed: {error}") from error

    logger.info(
        "SPLADE query returned %d results in %.3f seconds.",
        len(results),
        time.perf_counter() - started_at,
    )
    return results
