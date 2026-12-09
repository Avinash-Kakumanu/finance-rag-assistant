import json
import logging
import os
from dataclasses import dataclass

import chromadb
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import NodeRelationship, NodeWithScore, RelatedNodeInfo, TextNode
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from pydantic import ValidationError

from src.config import (
    CHROMA_PERSIST_DIR,
    CHUNKS_DIR,
    COLLECTION_NAME,
    DENSE_TOP_K,
    DISTANCE_METRIC,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
)
from src.schemas import Chunk, ChunkingResult

logger = logging.getLogger(__name__)


class IndexingError(RuntimeError):
    """Raised when chunk loading, dense indexing, or retrieval fails."""


@dataclass
class IndexingResult:
    documents: list[ChunkingResult]
    chunks: list[Chunk]


def load_chunks() -> IndexingResult:
    """Load and validate all chunk JSON files configured in CHUNKS_DIR."""
    documents: list[ChunkingResult] = []
    chunks: list[Chunk] = []

    for path in sorted(CHUNKS_DIR.glob("*-chunks.json")):
        try:
            result = ChunkingResult.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as error:
            logger.exception("Failed to load or validate chunk file %s", path)
            raise IndexingError(
                f"Failed to load or validate chunk file '{path}': {error}"
            ) from error

        documents.append(result)
        chunks.extend(result.chunks)

    if not documents:
        raise IndexingError(f"No *-chunks.json files found in '{CHUNKS_DIR}'.")

    summary = f"Loaded {len(documents)} documents and {len(chunks)} chunks."
    print(summary)
    logger.info(summary)
    return IndexingResult(documents=documents, chunks=chunks)


def _chunk_metadata(chunk: Chunk) -> dict[str, str | int | float | bool]:
    values = chunk.model_dump(mode="json", exclude={"content"})
    metadata: dict[str, str | int | float | bool] = {}
    for key, value in values.items():
        if value is None:
            metadata[key] = "null"
        elif isinstance(value, (str, int, float)):
            metadata[key] = value
        else:
            metadata[key] = json.dumps(value, ensure_ascii=False)
    return metadata


def build_dense_index(chunks: list[Chunk] | None = None) -> VectorStoreIndex:
    """Create or open the persistent Chroma-backed dense vector index."""
    if chunks is None:
        chunks = load_chunks().chunks
    if not chunks:
        raise IndexingError("Cannot build a dense index without chunks.")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY is required to build the dense index.")
        raise IndexingError("OPENAI_API_KEY is required to build the dense index.")

    try:
        CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR))
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": DISTANCE_METRIC},
        )
        vector_store = ChromaVectorStore(chroma_collection=collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        embedding_model = OpenAIEmbedding(
            model=EMBEDDING_MODEL,
            api_key=api_key,
            dimensions=EMBEDDING_DIMENSIONS,
        )
        nodes = []
        for chunk in chunks:
            metadata = _chunk_metadata(chunk)
            nodes.append(
                TextNode(
                    id_=chunk.chunk_id,
                    text=chunk.content,
                    metadata=metadata,
                    excluded_embed_metadata_keys=list(metadata),
                    relationships={
                        NodeRelationship.SOURCE: RelatedNodeInfo(node_id=chunk.document_id)
                    },
                )
            )
        index = VectorStoreIndex(
            nodes=nodes,
            storage_context=storage_context,
            embed_model=embedding_model,
        )
    except Exception as error:
        logger.exception("Failed to build the persistent dense vector index")
        raise IndexingError(f"Failed to build the dense vector index: {error}") from error

    logger.info("Indexed %d chunks in Chroma collection '%s'.", len(chunks), COLLECTION_NAME)
    return index


def query_dense_index(
    index: VectorStoreIndex,
    query: str,
    top_k: int = DENSE_TOP_K,
) -> list[NodeWithScore]:
    """Retrieve the nearest chunks from the dense vector index."""
    if top_k < 1:
        raise IndexingError("top_k must be at least 1.")
    try:
        return index.as_retriever(similarity_top_k=top_k).retrieve(query)
    except Exception as error:
        logger.exception("Dense vector retrieval failed")
        raise IndexingError(f"Dense vector retrieval failed: {error}") from error
