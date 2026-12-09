import csv
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

from src.config import DATA_DIR
from src.indexing import unified_retriever

logger = logging.getLogger(__name__)

QUERY_TYPES = (
    "factual",
    "numerical",
    "procedural",
    "contextual",
    "comparative",
    "multi-section",
    "cross-document",
)
STRATEGIES = ("dense", "sparse", "hybrid", "parent_child", "tree")
K_VALUES = (1, 3, 5, 10)
METRIC_FIELDS = (
    "precision_at_k",
    "recall_at_k",
    "f1_at_k",
    "map_at_k",
    "mrr_at_k",
)
QUERIES_PATH = DATA_DIR / "eval_queries.jsonl"
RESULTS_DIR = DATA_DIR / "eval_results"
PER_QUERY_PATH = RESULTS_DIR / "retrieval_metrics_per_query.csv"
BY_TYPE_PATH = RESULTS_DIR / "retrieval_metrics_by_type.csv"


class EvaluationError(RuntimeError):
    """Raised when evaluation input is invalid or output cannot be written."""


@dataclass
class EvalQuery:
    query: str
    query_type: str
    ground_truth_chunk_ids: list[str]


def load_queries(path: Path = QUERIES_PATH) -> list[EvalQuery]:
    queries: list[EvalQuery] = []
    try:
        with path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    record: Any = json.loads(line)
                except json.JSONDecodeError as error:
                    raise EvaluationError(
                        f"Invalid JSON on line {line_number} of '{path}': {error}"
                    ) from error

                if not isinstance(record, dict):
                    raise EvaluationError(
                        f"Evaluation record on line {line_number} must be an object."
                    )
                query = record.get("query")
                query_type = record.get("query_type")
                ground_truth = record.get("ground_truth_chunk_ids")
                if not isinstance(query, str) or not query.strip():
                    raise EvaluationError(
                        f"Evaluation record on line {line_number} has no valid query."
                    )
                if query_type not in QUERY_TYPES:
                    raise EvaluationError(
                        f"Evaluation record on line {line_number} has unsupported "
                        f"query_type '{query_type}'."
                    )
                if (
                    not isinstance(ground_truth, list)
                    or not ground_truth
                    or any(not isinstance(chunk_id, str) or not chunk_id for chunk_id in ground_truth)
                ):
                    raise EvaluationError(
                        f"Evaluation record on line {line_number} must have a non-empty "
                        "ground_truth_chunk_ids list of strings."
                    )
                if len(set(ground_truth)) != len(ground_truth):
                    raise EvaluationError(
                        f"Evaluation record on line {line_number} has duplicate "
                        "ground-truth chunk IDs."
                    )
                queries.append(
                    EvalQuery(
                        query=query,
                        query_type=query_type,
                        ground_truth_chunk_ids=ground_truth,
                    )
                )
    except OSError as error:
        raise EvaluationError(f"Unable to read evaluation queries from '{path}': {error}") from error

    if not queries:
        raise EvaluationError(f"No evaluation queries found in '{path}'.")
    return queries


def compute_metrics(
    retrieved_chunk_ids: list[str],
    ground_truth_chunk_ids: list[str],
    k: int,
) -> dict[str, float]:
    relevant = set(ground_truth_chunk_ids)
    ranked_ids: list[str] = []
    seen: set[str] = set()
    for chunk_id in retrieved_chunk_ids:
        if chunk_id not in seen:
            seen.add(chunk_id)
            ranked_ids.append(chunk_id)

    top_ids = ranked_ids[:k]
    relevant_count = sum(chunk_id in relevant for chunk_id in top_ids)
    precision = relevant_count / k
    recall = relevant_count / len(relevant)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    hits = 0
    precision_sum = 0.0
    reciprocal_rank = 0.0
    for rank, chunk_id in enumerate(top_ids, start=1):
        if chunk_id in relevant:
            hits += 1
            precision_sum += hits / rank
            if reciprocal_rank == 0.0:
                reciprocal_rank = 1.0 / rank
    average_precision = precision_sum / min(len(relevant), k)
    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "f1_at_k": f1,
        "map_at_k": average_precision,
        "mrr_at_k": reciprocal_rank,
    }


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    try:
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    except OSError as error:
        raise EvaluationError(f"Unable to write evaluation results to '{path}': {error}") from error


def evaluate() -> tuple[Path, Path]:
    queries = load_queries()
    per_query_rows: list[dict[str, Any]] = []
    grouped_metrics: dict[tuple[str, str, int], list[dict[str, float]]] = defaultdict(list)

    for query_index, eval_query in enumerate(queries, start=1):
        for strategy in STRATEGIES:
            results = unified_retriever.retrieve(
                eval_query.query,
                top_k=max(K_VALUES),
                strategy=strategy,
            )
            retrieved_ids = [result.chunk_id for result in results]
            for k in K_VALUES:
                metrics = compute_metrics(
                    retrieved_ids,
                    eval_query.ground_truth_chunk_ids,
                    k,
                )
                row: dict[str, Any] = {
                    "query_index": query_index,
                    "query": eval_query.query,
                    "query_type": eval_query.query_type,
                    "strategy": strategy,
                    "k": k,
                    **metrics,
                }
                per_query_rows.append(row)
                grouped_metrics[(eval_query.query_type, strategy, k)].append(metrics)

    try:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise EvaluationError(
            f"Unable to create evaluation results directory '{RESULTS_DIR}': {error}"
        ) from error
    metric_columns = list(METRIC_FIELDS)
    _write_csv(
        PER_QUERY_PATH,
        ["query_index", "query", "query_type", "strategy", "k", *metric_columns],
        per_query_rows,
    )

    by_type_rows = []
    for (query_type, strategy, k), records in sorted(grouped_metrics.items()):
        by_type_rows.append(
            {
                "query_type": query_type,
                "strategy": strategy,
                "query_count": len(records),
                "k": k,
                **{
                    metric: fmean(record[metric] for record in records)
                    for metric in METRIC_FIELDS
                },
            }
        )
    _write_csv(
        BY_TYPE_PATH,
        ["query_type", "strategy", "query_count", "k", *metric_columns],
        by_type_rows,
    )
    logger.info(
        "Evaluated %d queries across %d strategies. Wrote %s and %s.",
        len(queries),
        len(STRATEGIES),
        PER_QUERY_PATH,
        BY_TYPE_PATH,
    )
    return PER_QUERY_PATH, BY_TYPE_PATH


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    evaluate()


if __name__ == "__main__":
    main()
