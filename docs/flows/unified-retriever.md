# Unified retriever flow

## Interface
`retrieve(query, top_k, strategy) -> list[RetrievalResult]`

## Routing and normalization
1. Route to `dense`, `sparse`, `hybrid`, `parent_child`, or `tree`.
2. Resolve returned IDs to canonical chunks and deduplicate by `chunk_id`.
3. Return canonical content, score, page range, section path, metadata, and strategy.
4. Apply the requested top-k limit.

## Not implemented
- Metadata-filtered retrieval is not exposed.

## Tests
- `tests/test_unified_retriever.py` uses real canonical sample chunks.
- Calls dense and sparse strategies and verifies IDs and strategy labels.
- Confirms duplicate dense results are deduplicated.
