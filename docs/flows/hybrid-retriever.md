# Hybrid retriever flow

## Retrieve
1. Query the persistent dense index and SPLADE index independently.
2. Sum Reciprocal Rank Fusion contributions from each result's rank.
3. Deduplicate using canonical `chunk_id`.
4. Resolve result content and metadata from canonical chunks.

## Knobs
- `HYBRID_TOP_K` sets candidate and final result limits.
- `RRF_K` controls rank-fusion smoothing (default: 60).
- Dense embedding and persistent-index settings come from `config.py`.

## Not implemented
- Metadata filtering across the dense and sparse candidate sets is not exposed.

## Tests
- `tests/test_hybrid_retriever.py` uses real sample chunks with retrieval hits mocked.
- Calls `retrieve_hybrid` and verifies the expected chunk and RRF score.
- Confirms duplicate chunk IDs appear only once.
