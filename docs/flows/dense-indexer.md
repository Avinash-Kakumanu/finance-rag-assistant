# Dense indexer flow

## Build
1. Load `*-chunks.json` files from `CHUNKS_DIR`.
2. Validate each file as a `ChunkingResult`.
3. Convert chunks to LlamaIndex nodes, keeping canonical `chunk_id` and metadata.
4. Embed with OpenAI and persist vectors in the configured Chroma collection.

## Retrieve
1. Create a similarity retriever over the index.
2. Return the nearest nodes for the query.

## Knobs
- `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`, `DISTANCE_METRIC`
- `CHROMA_PERSIST_DIR`, `COLLECTION_NAME`, `DENSE_TOP_K`

## Not implemented
- Metadata-filtered retrieval is not exposed.

## Tests
- `tests/test_indexer.py` uses a real canonical sample chunk.
- Builds and queries the dense index for that chunk.
- Verifies the returned chunk ID, document ID, content, and metadata.
