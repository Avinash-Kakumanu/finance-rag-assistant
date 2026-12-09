# Agent contracts

## Purpose
Shared type definitions for agent inputs, state, outputs, and retrieval tools.
These contracts define data shapes only; they contain no runtime workflow logic.

## Exports
- `AgentState`: required `query`; optional `strategy`, `top_k`, `answer`, and `error`; `retrieval_results` defaults to an empty list.
- `AgentInput`: required `query`; optional `strategy` and `top_k`.
- `AgentOutput`: required `answer`; `retrieval_results` defaults to an empty list; optional `error`.
- `RAGToolContract`: protocol with `retrieve(query, strategy, top_k=None) -> list[RetrievalResult]`.

## Dependency
- Imports `RetrievalResult` from `src.indexing.unified_retriever`.

## Not implemented
- No agent logic, retrieval tools, or graph orchestration.

## Tests
- `tests/test_contracts.py` verifies all exports can be imported.
- Instantiates `AgentState`, `AgentInput`, and `AgentOutput` with valid data.
- Confirms the retrieval-results default is independent and the protocol can be subclassed and used as a type.
