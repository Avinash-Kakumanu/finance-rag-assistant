# Variable-depth Tree flow

## Build
1. Load canonical chunks and their section paths/details.
2. Create document, section, and chunk-reference nodes with variable-depth links.
3. Persist node relationships and canonical chunk IDs as JSON; chunk content is not copied.

## Retrieve
1. Retrieve top-k dense candidate chunks from the persistent Chroma index.
2. Resolve each candidate's chunk-reference node and expand its parent section context.
3. Apply `TREE_MAX_DEPTH` to candidate depth and resolve content from canonical JSON.

## Knobs
- `TREE_TOP_K`
- `TREE_MAX_DEPTH` (`None` means unlimited)
- `TREE_RELATIONSHIPS_PATH`

## Not implemented
- Sibling/child context expansion is not implemented.
- Metadata filtering is not exposed.

## Tests
- `tests/test_tree_indexer.py` builds from a real canonical chunk file.
- Mocks the dense candidate and checks canonical ID, score, and parent context.
- Verifies variable depth and `TREE_MAX_DEPTH` behavior.
