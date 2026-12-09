# LlamaParse Chunking v2

This folder contains a self-contained copy of the 25 existing LlamaParse JSON
extracts, a reconstructed LlamaParse v2 extraction script, the v2 chunking
pipeline, tests, validation, and reports. It also contains a snapshot of the
legacy chunker and its outputs in `chunk_llamaparse_legacy.py` and
`previous_chunked/`. It does not replace the original
`extraction_trials/chunk_llamaparse.py`, `extraction_trials/llamaparse/`, or
`extraction_trials/chunked/` files.

## Implemented chunking principles

1. **One shared pipeline:** process different PDF layouts using extracted
   element types rather than separate per-document chunking rules.
2. **Heading-aware context:** walk pages and elements in source order, maintain
   the active heading stack, and attach its path to each chunk.
3. **Reliable heading levels:** accept integer levels H1–H6, including skipped
   levels. Do not invent missing intermediate levels. A new heading removes
   headings at the same or deeper level before it is added.
4. **Conservative unreliable-heading handling:** missing, malformed,
   boolean, or out-of-range levels do not change the active stack. Preserve
   the heading text as content under the last reliable path, retain the
   original level/status in its element reference, and add a QA flag. Ordinary
   text is not guessed to be a heading. Before the first reliable heading, the
   path is empty.
5. **Section-bounded prose:** group neighboring prose toward 400 estimated
   tokens, with a 500-token maximum. Split oversized text at paragraph,
   sentence, and then word boundaries. Do not combine prose across different
   section paths.
6. **Lists:** preserve ordered/unordered and nested-list context; split long
   lists into groups where possible. Record a warning if an individual list
   item exceeds the estimated limit.
7. **Tables:** keep tables as table chunks, retain rows and parser concerns,
   and split large tables at row-group boundaries where possible. Record a
   warning when an indivisible table group exceeds the estimated limit.
8. **Images:** represent an image with useful extracted caption text as a
   figure caption in prose. Do not make a text chunk from an image without
   useful text; flag it for review.
9. **Page furniture:** exclude elements typed or labeled as headers or footers.
10. **Provenance:** include document/source identity, page range, section path,
    original heading levels, element types, source element references,
    estimated token count, and warnings.
11. **Overlap:** use zero overlap by default; section-path context is repeated
    in chunk metadata.
12. **Validation:** independently check chunk fields, IDs, page ranges and
    references, source mapping, reconstructed section paths, heading
    metadata, supported chunk metadata, and estimated token limits. The JSON
    report contains full issue details; the CSV contains per-document summary
    rows and individual issue rows.
13. **Token-count limitation:** token counts are explicitly estimates, not
    counts from an embedding model tokenizer. Select the production embedding
    model and its tokenizer before indexing.
14. **Separate hierarchy layer:** `build_hierarchy.py` reads existing chunk
    metadata and writes separate hierarchy JSON. It does not re-extract,
    rechunk, or edit chunk content. It shares active path prefixes, attaches
    chunk IDs and source references to their deepest section, aggregates page
    spans, and keeps a later re-entry into a section as a distinct occurrence.
    Chunks with empty paths attach directly to the document root.

## Run from the `src/` directory

The extractor submits PDF files to LlamaParse. It uses
`LLAMA_CLOUD_API_KEY` from the environment, or reads it from `src/.env.llamaparse`.
It does not print or save the API key. The default parse tier is
`cost_effective` (3 credits per page); set the tier and output folder
explicitly when invoking it.

Example extraction of two PDFs:

```bash
python3 extraction_trials/chunking_v2/extract_llamaparse.py \
  data/pdfs/beginners-guide-capital-markets.pdf \
  additional_official_sources/sebi/materials/corporate-actions-dividends-bonus-splits.pdf \
  --tier cost_effective \
  --version latest \
  --output-dir extraction_trials/chunking_v2/extraction_spot_check
```

Compare re-extractions with the saved source JSONs:

```bash
python3 extraction_trials/chunking_v2/compare_llamaparse.py
```

Run the unit tests:

```bash
python3 -m unittest discover -s extraction_trials/chunking_v2 -p 'test_*.py' -v
```

Generate or regenerate the v2 chunks:

```bash
python3 extraction_trials/chunking_v2/chunk_llamaparse.py
```

Validate the generated chunks and write both reports:

```bash
python3 extraction_trials/chunking_v2/validate_chunks.py
```

Build a hierarchy for one document first:

```bash
python3 extraction_trials/chunking_v2/build_hierarchy.py \
  --document-id how-to-buy-and-sell-shares \
  --output-dir extraction_trials/chunking_v2/hierarchy_sample
```

Build separate hierarchy JSON files for all documents:

```bash
python3 extraction_trials/chunking_v2/build_hierarchy.py \
  --output-dir extraction_trials/chunking_v2/hierarchy
```

The chunker writes per-document chunk JSON files and a summary to
`data/json_chunks/`. Its default input JSONs are in `data/json_extracts/`.
Running it again replaces matching files in that output directory only. It
leaves the original chunker and its outputs unchanged. The archived
`previous_chunked/` files are not used by the v2 scripts.

The validator writes:

- `validation-report.json` — detailed machine-readable validation results.
- `validation-report.csv` — document summaries plus one row per issue.
- `extraction-spot-check.json` and `extraction-spot-check.csv` — comparison of
  the two Cost-effective re-extractions against their saved JSONs.
- `hierarchy_sample/` — prototype hierarchy for the sample document.
- `hierarchy/` — hierarchy JSON for each document, plus a hierarchy summary.

Some legacy script and auxiliary paths above do not have a clearly identifiable
counterpart in the current project layout, so they are retained as historical
references rather than replaced with guessed paths.

## Current corpus run

The v2 pipeline was run on all 25 existing LlamaParse JSON extracts:

- 1,012 source pages
- 2,663 chunks
- 0 validation errors
- 43 warnings for explicitly marked indivisible elements over the estimated
  token limit

These deterministic checks establish consistency with the extracted JSON and
the chunk metadata. They do not prove that the parser identified semantically
correct headings; flagged or questionable source extraction still requires
review against the JSON and, when needed, the original PDF.

## Extraction spot check

Two small PDFs were re-extracted with LlamaParse v2 using
`cost_effective` and `version=latest`:

| PDF | Pages (saved/recheck) | Elements (saved/recheck) | Same-index exact item matches | Recheck credits |
|---|---:|---:|---:|---:|
| Beginner's Guide to the Capital Markets | 16 / 16 | 119 / 119 | 114 / 119 | 48 |
| Corporate Actions: Dividends, Bonus and Splits | 19 / 19 | 124 / 122 | 90 / 120 | 57 |

Both jobs completed with the expected tier and page counts. The second extraction
is structurally similar but not identical: its element type counts changed.
The first also had several item-level content/metadata differences despite
matching element totals and types. The earlier saved jobs do not record a
specific parser version, while the rechecks requested `latest`, so exact output
reproducibility is not established. The recheck JSONs are kept separately in
`extraction_spot_check/`; they do not replace the original JSONs.
