import csv
import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Any

from src import config
from src.indexing import unified_retriever

logger = logging.getLogger(__name__)

STRATEGIES = ("dense", "sparse", "hybrid", "parent_child", "tree")
DENSE_BACKED_STRATEGIES = frozenset({"dense", "hybrid", "parent_child", "tree"})
K_VALUES = (1, 3, 5, 10)
METRIC_FIELDS = (
    "precision_at_k",
    "recall_at_k",
    "f1_at_k",
    "map_at_k",
    "mrr_at_k",
)
QUERIES_PATH = config.EVAL_QUERIES_PATH
RESULTS_PATH = config.RETRIEVAL_METRICS_PATH


class EvaluationError(RuntimeError):
    """Raised when evaluation input is invalid or output cannot be written."""


@dataclass
class EvalReference:
    document_id: str | None = None
    chunk_ids: list[str] = field(default_factory=list)
    sections: list[str] = field(default_factory=list)
    page_start: int | None = None
    page_end: int | None = None


@dataclass
class EvalQuery:
    query_id: str
    query: str
    query_type: str
    gold_chunk_ids: list[str]
    references: list[EvalReference] = field(default_factory=list)


def _count_embedding_tokens(texts: list[str]) -> int:
    try:
        import tiktoken
    except ImportError:
        return sum(max(1, len(text) // 4) for text in texts)

    encoding = tiktoken.get_encoding(config.EMBEDDING_TOKENIZER_ENCODING)
    return sum(len(encoding.encode(text)) for text in texts)


def _estimate_embedding_cost(total_tokens: int) -> float:
    return (total_tokens / 1_000_000) * config.EMBEDDING_COST_PER_1M_TOKENS


def load_queries(path: Path = QUERIES_PATH) -> list[EvalQuery]:
    queries: list[EvalQuery] = []
    seen_query_ids: set[str] = set()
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

                query_id = record.get("query_id")
                query = record.get("query")
                query_type = record.get("query_type")
                references = record.get("references")
                if not isinstance(query_id, str) or not query_id.strip():
                    raise EvaluationError(
                        f"Evaluation record on line {line_number} has no valid query_id."
                    )
                if query_id in seen_query_ids:
                    raise EvaluationError(
                        f"Evaluation record on line {line_number} duplicates "
                        f"query_id '{query_id}'."
                    )
                if not isinstance(query, str) or not query.strip():
                    raise EvaluationError(
                        f"Evaluation record on line {line_number} has no valid query."
                    )
                if not isinstance(query_type, str) or not query_type:
                    raise EvaluationError(
                        f"Evaluation record on line {line_number} has no valid query_type."
                    )
                if not isinstance(references, list) or not references:
                    raise EvaluationError(
                        f"Evaluation record on line {line_number} must have non-empty "
                        "references with chunk_ids."
                    )

                gold_chunk_ids: list[str] = []
                parsed_references: list[EvalReference] = []
                for reference in references:
                    if not isinstance(reference, dict):
                        raise EvaluationError(
                            f"Evaluation record on line {line_number} contains an "
                            "invalid reference."
                        )
                    chunk_ids = reference.get("chunk_ids")
                    if (
                        not isinstance(chunk_ids, list)
                        or any(not isinstance(chunk_id, str) or not chunk_id for chunk_id in chunk_ids)
                    ):
                        raise EvaluationError(
                            f"Evaluation record on line {line_number} contains invalid "
                            "reference chunk_ids."
                        )
                    document_id = reference.get("document_id")
                    sections = reference.get("sections", [])
                    page_start = reference.get("page_start")
                    page_end = reference.get("page_end")
                    if not isinstance(document_id, str) or not document_id:
                        raise EvaluationError(
                            f"Evaluation record on line {line_number} contains an "
                            "invalid reference document_id."
                        )
                    if not isinstance(sections, list) or any(
                        not isinstance(section, str) or not section.strip()
                        for section in sections
                    ):
                        raise EvaluationError(
                            f"Evaluation record on line {line_number} contains "
                            "invalid reference sections."
                        )
                    if (
                        isinstance(page_start, bool)
                        or not isinstance(page_start, int)
                        or isinstance(page_end, bool)
                        or not isinstance(page_end, int)
                        or page_start < 1
                        or page_end < page_start
                    ):
                        raise EvaluationError(
                            f"Evaluation record on line {line_number} contains "
                            "invalid reference page bounds."
                        )
                    parsed_references.append(
                        EvalReference(
                            document_id=document_id,
                            chunk_ids=list(chunk_ids),
                            sections=list(sections),
                            page_start=page_start,
                            page_end=page_end,
                        )
                    )
                    for chunk_id in chunk_ids:
                        if chunk_id not in gold_chunk_ids:
                            gold_chunk_ids.append(chunk_id)

                if not gold_chunk_ids:
                    raise EvaluationError(
                        f"Evaluation record on line {line_number} has no gold chunk IDs."
                    )

                queries.append(
                    EvalQuery(
                        query_id=query_id,
                        query=query,
                        query_type=query_type,
                        gold_chunk_ids=gold_chunk_ids,
                        references=parsed_references,
                    )
                )
                seen_query_ids.add(query_id)
    except OSError as error:
        raise EvaluationError(
            f"Unable to read evaluation queries from '{path}': {error}"
        ) from error

    if not queries:
        raise EvaluationError(f"No evaluation queries found in '{path}'.")
    return queries


def compute_metrics(
    retrieved_chunk_ids: list[str],
    gold_chunk_ids: list[str],
    k: int,
    references: list[EvalReference] | None = None,
    retrieved_results: list[Any] | None = None,
) -> dict[str, float]:
    if k < 1:
        raise ValueError("k must be at least 1.")
    if not gold_chunk_ids:
        raise ValueError("gold_chunk_ids must not be empty.")

    reference_units = references or [
        EvalReference(chunk_ids=[chunk_id]) for chunk_id in dict.fromkeys(gold_chunk_ids)
    ]
    if not reference_units:
        raise ValueError("gold references must not be empty.")

    ranked_results: list[tuple[str, Any]] = []
    seen: set[str] = set()
    for index, chunk_id in enumerate(retrieved_chunk_ids):
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        result = (
            retrieved_results[index]
            if retrieved_results is not None and index < len(retrieved_results)
            else None
        )
        ranked_results.append((chunk_id, result))

    covered_units: set[int] = set()
    relevant_ranks: list[int] = []
    for rank, (chunk_id, result) in enumerate(ranked_results[:k], start=1):
        matched_units = _matched_reference_units(
            chunk_id,
            result,
            reference_units,
        )
        newly_covered = matched_units - covered_units
        if newly_covered:
            relevant_ranks.append(rank)
            covered_units.update(newly_covered)

    relevant_count = len(relevant_ranks)
    precision = relevant_count / k
    recall = len(covered_units) / len(reference_units)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    precision_sum = 0.0
    for hits, rank in enumerate(relevant_ranks, start=1):
        precision_sum += hits / rank
    average_precision = precision_sum / min(len(reference_units), k)
    reciprocal_rank = 1.0 / relevant_ranks[0] if relevant_ranks else 0.0
    return {
        "precision_at_k": _bounded_metric(precision),
        "recall_at_k": _bounded_metric(recall),
        "f1_at_k": _bounded_metric(f1),
        "map_at_k": _bounded_metric(average_precision),
        "mrr_at_k": _bounded_metric(reciprocal_rank),
    }


def _bounded_metric(value: float) -> float:
    return min(1.0, max(0.0, value))


def _result_value(result: Any, key: str) -> Any:
    if isinstance(result, dict):
        return result.get(key)
    return getattr(result, key, None)


def _section_paths(value: Any) -> list[tuple[str, ...]]:
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, (list, tuple)):
        values = [item for item in value if isinstance(item, str)]
    else:
        return []
    paths = []
    for item in values:
        components = tuple(
            re.sub(r"\s+", " ", component.casefold()).strip()
            for component in item.split(">")
        )
        components = tuple(component for component in components if component)
        if components:
            paths.append(components)
    return paths


def _sections_overlap(result_sections: Any, reference_sections: list[str]) -> bool:
    result_paths = _section_paths(result_sections)
    reference_paths = _section_paths(reference_sections)
    if not result_paths or not reference_paths:
        return True
    for result_path in result_paths:
        for reference_path in reference_paths:
            if len(reference_path) == 1 and reference_path[0] in result_path:
                return True
            shared_depth = min(len(result_path), len(reference_path))
            if result_path[:shared_depth] == reference_path[:shared_depth]:
                return True
    return False


def _matched_reference_units(
    chunk_id: str,
    result: Any,
    references: list[EvalReference],
) -> set[int]:
    matches = {
        index
        for index, reference in enumerate(references)
        if chunk_id in reference.chunk_ids
    }
    if result is None:
        return matches

    document_id = _result_value(result, "document_id")
    page_start = _result_value(result, "page_start")
    page_end = _result_value(result, "page_end")
    section_path = _result_value(result, "section_path")
    if (
        not isinstance(document_id, str)
        or isinstance(page_start, bool)
        or not isinstance(page_start, int)
        or isinstance(page_end, bool)
        or not isinstance(page_end, int)
    ):
        return matches

    overlap_matches = {
        index
        for index, reference in enumerate(references)
        if reference.document_id == document_id
        and reference.page_start is not None
        and reference.page_end is not None
        and page_start <= reference.page_end
        and reference.page_start <= page_end
        and _sections_overlap(section_path, reference.sections)
    }
    return matches | overlap_matches


def _write_csv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, Any]],
) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    except OSError as error:
        raise EvaluationError(
            f"Unable to write evaluation results to '{path}': {error}"
        ) from error


def evaluate() -> Path:
    queries = load_queries()
    rows: list[dict[str, Any]] = []
    grouped_metrics: dict[tuple[str, int], list[dict[str, float]]] = defaultdict(list)
    grouped_metrics_by_type: dict[
        tuple[str, str, int], list[dict[str, float]]
    ] = defaultdict(list)
    embedding_tokens_by_strategy = {strategy: 0 for strategy in STRATEGIES}
    total_embedding_tokens = 0

    for eval_query in queries:
        for strategy in STRATEGIES:
            results = unified_retriever.retrieve(
                eval_query.query,
                top_k=max(K_VALUES),
                strategy=strategy,
            )
            if strategy in DENSE_BACKED_STRATEGIES:
                query_tokens = _count_embedding_tokens([eval_query.query])
                embedding_tokens_by_strategy[strategy] += query_tokens
                total_embedding_tokens += query_tokens
            retrieved_ids = [result.chunk_id for result in results]
            for k in K_VALUES:
                metrics = compute_metrics(
                    retrieved_ids,
                    eval_query.gold_chunk_ids,
                    k,
                    references=eval_query.references,
                    retrieved_results=results,
                )
                rows.append(
                    {
                        "row_type": "query",
                        "query_id": eval_query.query_id,
                        "query": eval_query.query,
                        "query_type": eval_query.query_type,
                        "retrieved_chunk_ids": "|".join(retrieved_ids[:k]),
                        "strategy": strategy,
                        "k": k,
                        "query_count": "",
                        "embedding_tokens": "",
                        "embedding_cost_usd": "",
                        **metrics,
                    }
                )
                grouped_metrics[(strategy, k)].append(metrics)
                grouped_metrics_by_type[
                    (eval_query.query_type, strategy, k)
                ].append(metrics)

    for (strategy, k), records in sorted(grouped_metrics.items()):
        rows.append(
            {
                "row_type": "summary",
                "query_id": "",
                "query": "",
                "query_type": "all",
                "retrieved_chunk_ids": "",
                "strategy": strategy,
                "k": k,
                "query_count": len(records),
                "embedding_tokens": "",
                "embedding_cost_usd": "",
                **{
                    metric: fmean(record[metric] for record in records)
                    for metric in METRIC_FIELDS
                },
            }
        )

    for strategy, embedding_tokens in embedding_tokens_by_strategy.items():
        rows.append(
            {
                "row_type": "summary",
                "query_id": "",
                "query": "",
                "query_type": "all",
                "retrieved_chunk_ids": "",
                "strategy": strategy,
                "k": "",
                "query_count": len(queries),
                "embedding_tokens": embedding_tokens,
                "embedding_cost_usd": (
                    f"{_estimate_embedding_cost(embedding_tokens):.6f}"
                ),
                **{metric: "" for metric in METRIC_FIELDS},
            }
        )

    for (query_type, strategy, k), records in sorted(
        grouped_metrics_by_type.items()
    ):
        rows.append(
            {
                "row_type": "summary",
                "query_id": "",
                "query": "",
                "query_type": query_type,
                "retrieved_chunk_ids": "",
                "strategy": strategy,
                "k": k,
                "query_count": len(records),
                "embedding_tokens": "",
                "embedding_cost_usd": "",
                **{
                    metric: fmean(record[metric] for record in records)
                    for metric in METRIC_FIELDS
                },
            }
        )

    _write_csv(
        RESULTS_PATH,
        [
            "row_type",
            "query_id",
            "query",
            "query_type",
            "retrieved_chunk_ids",
            "strategy",
            "k",
            "query_count",
            *METRIC_FIELDS,
            "embedding_tokens",
            "embedding_cost_usd",
        ],
        rows,
    )
    logger.info(
        "Evaluated %d queries across %d strategies using %d embedding input tokens; "
        "estimated embedding cost: $%.6f. Wrote %s.",
        len(queries),
        len(STRATEGIES),
        total_embedding_tokens,
        _estimate_embedding_cost(total_embedding_tokens),
        RESULTS_PATH,
    )
    return RESULTS_PATH


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    evaluate()


if __name__ == "__main__":
    main()
