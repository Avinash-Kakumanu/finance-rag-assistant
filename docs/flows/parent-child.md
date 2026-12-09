# Parent–Child flow

## Build
1. Load canonical chunks.
2. Create in-memory document and section nodes from each chunk's `section_path`.
3. Link section nodes to parent nodes and chunks as children.
4. Load the persistent dense index for child retrieval.

## Retrieve
1. Search the dense index for matching chunks.
2. Deduplicate canonical chunk IDs.
3. Follow each chunk's parent links and return its section-heading context.

## Knobs
- `PARENT_CHILD_TOP_K`
- Dense embedding and Chroma settings in `config.py`

## Not implemented
- Parent–Child relationships are not persisted separately.
- Metadata-filtered retrieval is not exposed.

## Tests
- `tests/test_parent_child.py` uses a real sample chunk with a mocked dense hit.
- Builds relationships and calls `retrieve_parent_child`.
- Verifies the chunk ID and parent section context.
