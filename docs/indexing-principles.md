# Indexing Principles — Finance Assistant (V1)

## 1. Core Rules

- Existing canonical JSON chunks are the **single source of truth**.
- Do not re-extract, re-chunk, modify, or overwrite canonical data.
- Preserve `chunk_id`, `document_id`, content, page numbers, section paths, and metadata.
- All derived indexes must retain references to canonical chunk IDs.
- Do not duplicate canonical content unnecessarily.
- Build all four strategies independently from the same canonical source.

## 2. Indexing Strategies

Implement these four strategies:

| Strategy | Approach |
|---|---|
| Vector | Dense semantic retrieval |
| Hybrid | Dense retrieval + SPLADE sparse retrieval + RRF fusion |
| Parent–Child | Retrieve child chunks, resolve parent context |
| Tree | Variable-depth hierarchy built from canonical section paths using LlamaIndex, with dense candidate retrieval and custom tree-based context expansion |

### Vector
- Framework: LlamaIndex
- Vector DB: ChromaDB
- Embeddings: OpenAI `text-embedding-3-small` (initial baseline)
- Similarity: Cosine
- Preserve canonical IDs and metadata.

### Hybrid
- Dense: ChromaDB.
- Sparse: SPLADE.
- Fusion: Reciprocal Rank Fusion (RRF).
- Retrieve independently, fuse rankings, deduplicate by canonical ID.
- Keep sparse indexing separate if the ChromaDB deployment does not support the required SPLADE representation.

### Parent–Child
- Use LlamaIndex node relationships/references.
- Retrieve child chunks and resolve their parent context.
- Store relationships and parent context only as needed.
- Preserve child and canonical chunk IDs.

### Tree
- Use LlamaIndex for Tree construction from existing `section_path` and `section_path_details`.
- Preserve the original document hierarchy and allow uneven/variable-depth branches.
- Store `node_id`, `parent_id`, `child_ids`, `depth`, `node_type`, and canonical chunk ID references.
- Store relationships in JSON initially.
- Do not duplicate canonical chunk content in the tree store.
- Use dense semantic search against the existing chunk embeddings in ChromaDB to identify relevant candidate chunks.
- Use custom Tree traversal to expand relevant hierarchical context through parent, child, and sibling nodes where appropriate.
- Resolve the final canonical chunk IDs against canonical JSON for actual content.
- Integrate custom Tree retrieval with LlamaIndex; do not rely on LlamaIndex TreeIndex to reconstruct the original PDF hierarchy automatically.

## 3. Unified Retrieval Contract

Every strategy must expose:

`retrieve(query, top_k) -> list[RetrievalResult]`

Each result should preserve:
- `chunk_id`, `document_id`, `text`
- `score`, `retrieval_strategy`
- `page_start`, `page_end`, `section_path`
- Relevant metadata and retrieval provenance/rank.

A shared adapter must resolve canonical IDs, deduplicate, normalise results, preserve provenance, and apply final top-K.

LangGraph must interact with this common interface, not individual index internals.

## 4. Technology Decisions

| Component | V1 Decision |
|---|---|
| Canonical source | Existing JSON |
| Embeddings | OpenAI `text-embedding-3-small` |
| Indexing/retrieval framework | LlamaIndex |
| Dense vector storage | ChromaDB |
| Similarity | Cosine |
| Sparse retrieval | SPLADE |
| Hybrid fusion | RRF |
| Parent–Child | LlamaIndex relationships/references |
| Tree construction | LlamaIndex |
| Tree retrieval | Dense candidate search + custom tree traversal integrated with LlamaIndex |
| Tree relationship storage | JSON |
| Orchestration | Existing LangGraph |
| LLM/integrations | Existing LangChain components |

These are the agreed V1 choices. Do not independently substitute technologies.

## 5. Required Infrastructure

- Existing canonical JSON files.
- Python indexing application/environment.
- OpenAI API access for embeddings.
- Persistent ChromaDB storage.
- SPLADE model/runtime and sparse-index persistence.
- Parent context/document store, only where required.
- JSON file for tree relationships.
- Central configuration for model, paths, top-K, RRF and tree parameters.
- Logging for indexing, retrieval, errors and latency.

## 6. Implementation Order

1. Canonical loader and LlamaIndex node conversion.
2. Dense vector indexing in ChromaDB.
3. SPLADE sparse indexing.
4. Hybrid retrieval and RRF.
5. Parent–Child relationship/index construction.
6. Parent–Child retrieval.
7. Variable-depth Tree construction using LlamaIndex.
8. Dense candidate retrieval + custom Tree traversal and context expansion.
9. Unified retrieval adapter.
10. LangGraph integration.
11. Evaluation across all four strategies.

## 7. Evaluation

- Use the same test queries and ground-truth canonical chunk IDs for all strategies.
- Start with candidate Top-10 and final context Top-5.
- Evaluate Precision@5, Recall@5, F1@5, MAP, MRR, latency and retrieval cost.
- Evaluate the final canonical evidence returned after Parent–Child/Tree context expansion.
- Keep ground-truth chunk IDs distinct from parent or section IDs.

## 8. Explicit Exclusions — V1

Do not introduce:
- Re-extraction or re-chunking.
- Neo4j or another graph database.
- Pinecone, Elasticsearch or another vector database.
- FAISS or another retrieval framework.
- BM25 as a replacement for SPLADE.
- Additional reranking models or retrieval pipelines.
- Duplicate retrieval implementations in LangChain.
- Kubernetes or distributed infrastructure without a demonstrated requirement.

## 9. Copilot Instructions

Before implementing indexing-related work:

1. Read this file and follow it as the fixed V1 architecture.
2. Inspect the existing project structure and coding conventions.
3. Reuse existing components wherever possible.
4. Keep the four indexing strategies independent and use the unified retrieval contract.
5. Implement incrementally; avoid unrelated refactoring.
6. Do not change the agreed technologies, architecture, or data contracts without asking first.
7. If a genuine technical incompatibility or missing requirement is discovered, explain the issue and propose the smallest necessary change before implementing it.

**Priority:** Preserve canonical data, traceability, architectural consistency, and minimum effective complexity.