# Chunking flow

Implementation: `tests/chunk_llamaparse.py`

## Create chunks
1. Read each `*-llamaparse.json` file and process successful pages in order.
2. Skip page headers/footers; track valid heading levels as section context.
3. Group prose within a section and split text, lists, and tables as needed.
4. Preserve source references, page numbers, section paths, and QA flags.
5. Write one `*-chunks.json` file per input and a chunking summary JSON.

## Knobs
- `--input-dir`, `--output-dir`, `--source-dir`
- `--target-tokens` (default 400), `--max-tokens` (default 500)
- Token counts are approximate; output declares overlap as 0.

## Not implemented
- This script does not perform retrieval or indexing.

## Tests
- `tests/test_chunking.py` uses synthetic LlamaParse page and item fixtures.
- Calls `chunk_document` and validates the produced chunks.
- Checks section paths, chunk content, and QA flags.
