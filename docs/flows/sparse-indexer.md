# SPLADE sparse indexer flow

## Build
1. Load and validate canonical chunks through the shared loader.
2. Encode chunk text with the configured Transformers SPLADE model.
3. Store sparse term weights with canonical chunk and document IDs in JSON.

## Retrieve
1. Encode the query with SPLADE.
2. Score each stored vector by sparse inner product.
3. Resolve matching IDs to canonical chunks, sort by score, and return top-k.

## Knobs
- `SPLADE_MODEL`, `SPLADE_MAX_LENGTH`, `SPLADE_BATCH_SIZE`
- `SPARSE_INDEX_PATH`, `SPARSE_TOP_K`

## Not implemented
- Metadata filtering and a separate sparse-search service are not implemented.

## Tests
- `tests/test_sparse_indexer.py` indexes real canonical chunk files.
- Builds the sparse index and queries a sample chunk.
- Verifies the expected canonical chunk ID is returned.
