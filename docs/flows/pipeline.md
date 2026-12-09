# Current pipeline flow

```mermaid
flowchart TB
    Chunks["Canonical chunks<br/>data/json_chunks/*.json"]

    subgraph Build["Index building"]
        DenseBuild["src/indexing/indexer.py<br/>dense build"] --> DenseStore["data/chroma/"]
        SparseBuild["src/indexing/sparse_indexer.py<br/>SPLADE build"] --> SparseStore["data/splade_sparse_index.json"]
        TreeBuild["src/indexing/tree_indexer.py<br/>tree build"] --> TreeStore["data/tree_relationships.json"]
    end
    Chunks --> DenseBuild
    Chunks --> SparseBuild
    Chunks --> TreeBuild

    subgraph Retrieval["Retrieval"]
        Caller["Caller (Agent or user)"] --> Run["src/pipeline.py<br/>run(query, strategy, top_k)"]
        Run --> Unified["src/indexing/unified_retriever.py<br/>retrieve(query, top_k, strategy)"]
        Unified --> Route{"strategy"}
        Route --> Dense["dense<br/>indexer.py"]
        Route --> Sparse["sparse<br/>sparse_indexer.py"]
        Route --> Hybrid["hybrid<br/>hybrid_retriever.py"]
        Route --> ParentChild["parent_child<br/>parent_child.py"]
        Route --> Tree["tree<br/>tree_indexer.py"]
        Dense --> Results["RetrievalResult list"]
        Sparse --> Results
        Hybrid --> Results
        ParentChild --> Results
        Tree --> Results
    end

    DenseStore -.-> Dense
    SparseStore -.-> Sparse
    DenseStore -.-> Hybrid
    SparseStore -.-> Hybrid
    DenseStore -.-> ParentChild
    Chunks -.-> ParentChild
    DenseStore -.-> Tree
    TreeStore -.-> Tree
```

Chunking is complete and frozen; the canonical chunks are the shared input for index building.
