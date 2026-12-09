# Retrieval evaluation flow

## Input and retrieval
1. Load JSONL records from `data/eval_queries.jsonl`.
2. Each record supplies a query, query type, and ground-truth chunk IDs.
3. Call the unified retriever for `dense`, `sparse`, `hybrid`, `parent_child`, and `tree`.

## Metrics and output
1. Compute Precision@k, Recall@k, F1@k, MAP@k, and MRR@k.
2. Evaluate each metric at k=1, 3, 5, and 10.
3. Write per-query metrics to `data/eval_results/retrieval_metrics_per_query.csv`.
4. Write query-type averages to `data/eval_results/retrieval_metrics_by_type.csv`.

## Knobs
- Query file: `data/eval_queries.jsonl`
- K values: 1, 3, 5, 10
- Strategies: dense, sparse, hybrid, parent_child, tree
