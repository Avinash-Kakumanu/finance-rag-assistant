#!/usr/bin/env python3
"""Validate generated chunks against their LlamaParse source JSON."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from chunk_llamaparse import (
    ALLOWED_TOKEN_OVERRUN_WARNINGS,
    MAX_HEADING_LEVEL,
    PAGE_FURNITURE_TYPES,
    clean_inline_markup,
    estimate_tokens,
)


DEFAULT_INPUT_DIR = Path(__file__).resolve().parent / "llamaparse"
DEFAULT_CHUNK_DIR = Path(__file__).resolve().parent / "chunked"
DEFAULT_REPORT = Path(__file__).resolve().parent / "validation-report.json"
DEFAULT_CSV_REPORT = Path(__file__).resolve().parent / "validation-report.csv"
REQUIRED_DOCUMENT_FIELDS = {
    "document_id": str,
    "source_pdf": str,
    "source_page_count": int,
}
REQUIRED_CHUNK_FIELDS = {
    "chunk_id": str,
    "document_id": str,
    "source_pdf": str,
    "chunk_type": str,
    "content": str,
    "token_count_estimate": int,
    "page_start": int,
    "page_end": int,
    "section_path": list,
    "section_path_details": list,
    "element_types": list,
    "element_refs": list,
    "warnings": list,
}
ALLOWED_CHUNK_TYPES = {"prose", "list", "table", "code"}
ALLOWED_CHUNK_METADATA = set(REQUIRED_CHUNK_FIELDS) | {
    "ordered",
    "list_part",
    "list_parts",
    "table_rows",
    "table_part",
    "table_parts",
    "confidence_estimate",
    "language",
}


def is_positive_int(value: Any) -> bool:
    return type(value) is int and value > 0


def is_valid_heading_level(value: Any) -> bool:
    return type(value) is int and 1 <= value <= MAX_HEADING_LEVEL


def expected_item_paths(
    source: dict[str, Any],
) -> tuple[dict[tuple[int, int], dict[str, Any]], list[dict[str, Any]]]:
    path_by_ref: dict[tuple[int, int], dict[str, Any]] = {}
    unreliable_headings: list[dict[str, Any]] = []
    heading_stack: list[dict[str, Any]] = []

    for page in (source.get("items") or {}).get("pages") or []:
        page_number = page.get("page_number")
        if not is_positive_int(page_number):
            continue
        for item_index, item in enumerate(page.get("items") or []):
            if not isinstance(item, dict):
                continue
            labels = {
                box.get("label")
                for box in item.get("bbox") or []
                if isinstance(box, dict)
            }
            is_page_furniture = (
                item.get("type") in PAGE_FURNITURE_TYPES
                or bool(labels.intersection(PAGE_FURNITURE_TYPES))
            )
            if item.get("type") == "heading" and not is_page_furniture:
                level = item.get("level")
                if is_valid_heading_level(level):
                    heading_text = clean_inline_markup(
                        str(item.get("value") or item.get("md") or "")
                        .lstrip("# ")
                        .strip()
                    )
                    if heading_text:
                        heading_stack = [
                            heading
                            for heading in heading_stack
                            if heading["original_level"] < level
                        ]
                        heading_stack.append(
                            {"heading": heading_text, "original_level": level}
                        )
                else:
                    unreliable_headings.append(
                        {
                            "page_number": page_number,
                            "item_index": item_index,
                            "issue": (
                                "missing_heading_level"
                                if "level" not in item or level is None
                                else "invalid_heading_level"
                            ),
                        }
                    )

            path_by_ref[(page_number, item_index)] = {
                "section_path": [heading["heading"] for heading in heading_stack],
                "section_path_details": [dict(heading) for heading in heading_stack],
                "type": item.get("type", "unknown"),
            }

    return path_by_ref, unreliable_headings


def add_issue(
    issues: list[dict[str, Any]],
    severity: str,
    code: str,
    message: str,
    **details: Any,
) -> None:
    issue = {
        "severity": severity,
        "code": code,
        "message": message,
    }
    if details:
        issue["details"] = details
    issues.append(issue)


def validate_document(source: dict[str, Any], chunked: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    document = chunked.get("document")
    if not isinstance(document, dict):
        document = {}
        add_issue(issues, "error", "missing_document_metadata", "Document metadata must be an object.")

    for field, expected_type in REQUIRED_DOCUMENT_FIELDS.items():
        value = document.get(field)
        if not isinstance(value, expected_type) or (
            expected_type is str and not value.strip()
        ):
            add_issue(
                issues,
                "error",
                "invalid_document_metadata",
                f"Required document metadata '{field}' is missing or invalid.",
                field=field,
                value=value,
            )
    if type(document.get("source_page_count")) is not int:
        page_count = 0
    else:
        page_count = document["source_page_count"]
    if page_count != len((source.get("items") or {}).get("pages") or []):
        add_issue(
            issues,
            "error",
            "page_count_mismatch",
            "Chunk document page count does not match the source JSON.",
            expected=len((source.get("items") or {}).get("pages") or []),
            actual=page_count,
        )

    source_job = source.get("job") or {}
    source_id = source_job.get("id")
    if document.get("source_job_id") != source_id:
        add_issue(
            issues,
            "error",
            "source_job_id_mismatch",
            "Chunk document source job ID does not match the source JSON.",
        )

    document_id = document.get("document_id")
    chunks = chunked.get("chunks")
    if not isinstance(chunks, list):
        add_issue(issues, "error", "invalid_chunks", "The chunks field must be an array.")
        chunks = []
    if chunked.get("chunk_count") != len(chunks):
        add_issue(
            issues,
            "error",
            "chunk_count_mismatch",
            "chunk_count does not match the number of chunk records.",
            expected=len(chunks),
            actual=chunked.get("chunk_count"),
        )

    chunking = chunked.get("chunking")
    if not isinstance(chunking, dict):
        chunking = {}
        add_issue(issues, "error", "missing_chunking_metadata", "Chunking metadata must be an object.")
    max_tokens = chunking.get("max_tokens")
    if not is_positive_int(max_tokens):
        add_issue(
            issues,
            "error",
            "invalid_max_tokens",
            "chunking.max_tokens must be a positive integer.",
        )
        max_tokens = 0
    if chunking.get("token_count_method") != "approximate":
        add_issue(
            issues,
            "error",
            "unexpected_token_count_method",
            "This chunker version must identify its token count as approximate.",
            actual=chunking.get("token_count_method"),
        )
    if not is_positive_int(chunking.get("target_tokens")):
        add_issue(
            issues,
            "error",
            "invalid_target_tokens",
            "chunking.target_tokens must be a positive integer.",
        )
    if type(chunking.get("overlap")) is not int or chunking.get("overlap") != 0:
        add_issue(
            issues,
            "error",
            "unexpected_overlap",
            "This chunking version expects overlap to be the integer 0.",
            actual=chunking.get("overlap"),
        )

    path_by_ref, unreliable_headings = expected_item_paths(source)
    qa_flags = chunked.get("qa_flags")
    if not isinstance(qa_flags, list):
        add_issue(issues, "error", "invalid_qa_flags", "qa_flags must be an array.")
        qa_flags = []
    recorded_flags = {
        (flag.get("page_number"), flag.get("item_index"), flag.get("issue"))
        for flag in qa_flags
        if isinstance(flag, dict)
    }
    for heading in unreliable_headings:
        flag_key = (
            heading["page_number"],
            heading["item_index"],
            heading["issue"],
        )
        if flag_key not in recorded_flags:
            add_issue(
                issues,
                "error",
                "missing_unreliable_heading_flag",
                "A missing or invalid heading level was not recorded in qa_flags.",
                **heading,
            )

    seen_chunk_ids: set[str] = set()
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            add_issue(
                issues,
                "error",
                "invalid_chunk_record",
                "Chunk records must be objects.",
                chunk_index=index,
            )
            continue
        for field, expected_type in REQUIRED_CHUNK_FIELDS.items():
            value = chunk.get(field)
            valid = isinstance(value, expected_type)
            if expected_type is int:
                valid = type(value) is int
            if not valid:
                add_issue(
                    issues,
                    "error",
                    "missing_or_invalid_chunk_field",
                    f"Required chunk field '{field}' is missing or invalid.",
                    chunk_index=index,
                    field=field,
                    value=value,
                )
        if chunk.get("document_id") != document_id:
            add_issue(
                issues,
                "error",
                "chunk_document_id_mismatch",
                "Chunk document_id does not match document metadata.",
                chunk_id=chunk.get("chunk_id"),
            )
        chunk_id = chunk.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id.startswith(
            f"{document_id}:"
        ):
            add_issue(
                issues,
                "error",
                "invalid_chunk_id",
                "Chunk IDs must be non-empty and prefixed by their document ID.",
                chunk_id=chunk_id,
            )
        if isinstance(chunk_id, str):
            if chunk_id in seen_chunk_ids:
                add_issue(
                    issues,
                    "error",
                    "duplicate_chunk_id",
                    "Chunk IDs must be unique within a document.",
                    chunk_id=chunk_id,
                )
            seen_chunk_ids.add(chunk_id)
        if chunk.get("source_pdf") != document.get("source_pdf"):
            add_issue(
                issues,
                "error",
                "chunk_source_pdf_mismatch",
                "Chunk source_pdf must match the document source path.",
                chunk_id=chunk_id,
            )
        if not isinstance(chunk.get("element_types"), list) or not all(
            isinstance(element_type, str) and element_type
            for element_type in chunk.get("element_types", [])
        ):
            add_issue(
                issues,
                "error",
                "invalid_element_types",
                "element_types must be a list of non-empty strings.",
                chunk_id=chunk_id,
            )
        confidence = chunk.get("confidence_estimate")
        if confidence is not None and (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not 0 <= confidence <= 1
        ):
            add_issue(
                issues,
                "error",
                "invalid_confidence_metadata",
                "confidence_estimate must be null or a number between 0 and 1.",
                chunk_id=chunk_id,
                value=confidence,
            )
        if not isinstance(chunk.get("content"), str) or not chunk.get("content", "").strip():
            add_issue(
                issues,
                "error",
                "empty_chunk_content",
                "Chunk content must be a non-empty string.",
                chunk_id=chunk_id,
            )
        if chunk.get("chunk_type") not in ALLOWED_CHUNK_TYPES:
            add_issue(
                issues,
                "error",
                "unexpected_chunk_type",
                "Chunk type is not one of the supported output types.",
                chunk_id=chunk_id,
                value=chunk.get("chunk_type"),
            )
        if not isinstance(chunk.get("source_pdf"), str) or not chunk.get("source_pdf", "").strip():
            add_issue(
                issues,
                "error",
                "missing_source_pdf",
                "Chunk source_pdf must be a non-empty relative source path.",
                chunk_id=chunk_id,
            )

        section_path = chunk.get("section_path")
        if not isinstance(section_path, list) or not all(
            isinstance(part, str) and part.strip() for part in section_path
        ):
            add_issue(
                issues,
                "error",
                "invalid_section_path",
                "section_path must be a list of non-empty strings.",
                chunk_id=chunk_id,
            )
            section_path = []
        section_details = chunk.get("section_path_details")
        if not isinstance(section_details, list) or any(
            not isinstance(detail, dict)
            or not isinstance(detail.get("heading"), str)
            or not is_valid_heading_level(detail.get("original_level"))
            for detail in section_details
        ):
            add_issue(
                issues,
                "error",
                "invalid_section_path_details",
                "section_path_details must preserve each heading and its original positive level.",
                chunk_id=chunk_id,
            )
            section_details = []
        elif [detail["heading"] for detail in section_details] != section_path:
            add_issue(
                issues,
                "error",
                "section_path_metadata_mismatch",
                "section_path and section_path_details disagree.",
                chunk_id=chunk_id,
            )

        refs = chunk.get("element_refs")
        if not isinstance(refs, list) or not refs:
            add_issue(
                issues,
                "error",
                "missing_element_references",
                "Each chunk must include at least one source element reference.",
                chunk_id=chunk_id,
            )
            refs = []
        referenced_paths: list[dict[str, Any]] = []
        reference_pages: list[int] = []
        for ref_index, ref in enumerate(refs):
            if not isinstance(ref, dict):
                add_issue(
                    issues,
                    "error",
                    "invalid_element_reference",
                    "Element references must be objects.",
                    chunk_id=chunk_id,
                    reference_index=ref_index,
                )
                continue
            page_number = ref.get("page_number")
            item_index = ref.get("item_index")
            if (
                type(page_number) is not int
                or page_number < 1
                or page_number > page_count
                or type(item_index) is not int
                or item_index < 0
            ):
                add_issue(
                    issues,
                    "error",
                    "invalid_element_reference_location",
                    "Element reference page/item location is out of range or malformed.",
                    chunk_id=chunk_id,
                    reference=ref,
                )
                continue
            expected = path_by_ref.get((page_number, item_index))
            if expected is None:
                add_issue(
                    issues,
                    "error",
                    "unresolved_element_reference",
                    "Element reference does not resolve to an item in the source JSON.",
                    chunk_id=chunk_id,
                    reference=ref,
                )
                continue
            if ref.get("type") != expected["type"]:
                add_issue(
                    issues,
                    "error",
                    "element_reference_type_mismatch",
                    "Element reference type differs from the source item type.",
                    chunk_id=chunk_id,
                    reference=ref,
                    expected=expected["type"],
                )
            reference_pages.append(page_number)
            referenced_paths.append(expected)
            if expected["type"] == "heading" and (
                "original_level" not in ref or "heading_level_status" not in ref
            ):
                add_issue(
                    issues,
                    "error",
                    "missing_original_heading_metadata",
                    "A retained unlevelled heading reference must preserve its original level and status.",
                    chunk_id=chunk_id,
                    reference=ref,
                )

        if referenced_paths:
            expected_path_signatures = {
                json.dumps(
                    (path["section_path"], path["section_path_details"]),
                    ensure_ascii=False,
                    sort_keys=True,
                )
                for path in referenced_paths
            }
            if len(expected_path_signatures) > 1:
                add_issue(
                    issues,
                    "warning",
                    "chunk_references_cross_sections",
                    "Source references resolve to more than one reliable section path.",
                    chunk_id=chunk_id,
                )
            if any(path["section_path"] != section_path for path in referenced_paths):
                add_issue(
                    issues,
                    "warning",
                    "section_path_mismatch",
                    "Chunk section_path differs from the path reconstructed from its source references.",
                    chunk_id=chunk_id,
                    expected_paths=[
                        path["section_path"] for path in referenced_paths
                    ],
                    actual=section_path,
                )
            if any(
                path["section_path_details"] != section_details
                for path in referenced_paths
            ):
                add_issue(
                    issues,
                    "warning",
                    "section_path_level_mismatch",
                    "Chunk heading levels differ from the levels reconstructed from its source references.",
                    chunk_id=chunk_id,
                )

        page_start = chunk.get("page_start")
        page_end = chunk.get("page_end")
        if (
            type(page_start) is not int
            or type(page_end) is not int
            or page_start < 1
            or page_end < page_start
            or page_end > page_count
        ):
            add_issue(
                issues,
                "error",
                "invalid_page_range",
                "Chunk page range must be ordered and within the source document.",
                chunk_id=chunk_id,
                page_start=page_start,
                page_end=page_end,
            )
        elif reference_pages and (
            page_start != min(reference_pages) or page_end != max(reference_pages)
        ):
            add_issue(
                issues,
                "error",
                "page_range_reference_mismatch",
                "Chunk page range does not match its referenced source pages.",
                chunk_id=chunk_id,
            )

        actual_token_count = estimate_tokens(chunk.get("content", ""))
        if chunk.get("token_count_estimate") != actual_token_count:
            add_issue(
                issues,
                "error",
                "token_count_mismatch",
                "Recorded approximate token count does not match the configured estimator.",
                chunk_id=chunk_id,
                expected=actual_token_count,
                actual=chunk.get("token_count_estimate"),
            )
        warnings = chunk.get("warnings")
        if not isinstance(warnings, list):
            warnings = []
        if max_tokens and actual_token_count > max_tokens:
            allowed = any(
                isinstance(warning, str)
                and warning in ALLOWED_TOKEN_OVERRUN_WARNINGS
                for warning in warnings
            )
            add_issue(
                issues,
                "warning" if allowed else "error",
                "token_limit_exception" if allowed else "token_limit_exceeded",
                "Chunk exceeds the configured estimated token limit."
                if not allowed
                else "Chunk exceeds the limit with an explicit indivisible-element warning.",
                chunk_id=chunk_id,
                token_count_estimate=actual_token_count,
                max_tokens=max_tokens,
            )

        unexpected_fields = sorted(set(chunk) - ALLOWED_CHUNK_METADATA)
        if unexpected_fields:
            add_issue(
                issues,
                "warning",
                "unexpected_chunk_metadata",
                "Chunk contains metadata fields not defined by this schema version.",
                chunk_id=chunk_id,
                fields=unexpected_fields,
            )
        if chunk.get("chunk_type") == "list" and (
            not is_positive_int(chunk.get("list_part"))
            or not is_positive_int(chunk.get("list_parts"))
            or chunk.get("list_part") > chunk.get("list_parts")
            or not isinstance(chunk.get("ordered"), bool)
        ):
            add_issue(
                issues,
                "error",
                "invalid_list_metadata",
                "List chunks require valid ordered/list_part/list_parts metadata.",
                chunk_id=chunk_id,
            )
        if chunk.get("chunk_type") == "table" and (
            not is_positive_int(chunk.get("table_part"))
            or not is_positive_int(chunk.get("table_parts"))
            or chunk.get("table_part") > chunk.get("table_parts")
            or not isinstance(chunk.get("table_rows"), list)
        ):
            add_issue(
                issues,
                "error",
                "invalid_table_metadata",
                "Table chunks require valid table part and row metadata.",
                chunk_id=chunk_id,
            )

    return {
        "document_id": document_id,
        "chunk_count": len(chunks),
        "error_count": sum(issue["severity"] == "error" for issue in issues),
        "warning_count": sum(issue["severity"] == "warning" for issue in issues),
        "issues": issues,
    }


def write_csv_report(report: dict[str, Any], report_path: Path) -> None:
    fieldnames = [
        "record_type",
        "document_id",
        "chunk_count",
        "error_count",
        "warning_count",
        "severity",
        "code",
        "message",
        "chunk_id",
        "details",
    ]
    with report_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for document in report["documents"]:
            writer.writerow(
                {
                    "record_type": "summary",
                    "document_id": document["document_id"],
                    "chunk_count": document["chunk_count"],
                    "error_count": document["error_count"],
                    "warning_count": document["warning_count"],
                }
            )
            for issue in document["issues"]:
                details = issue.get("details") or {}
                writer.writerow(
                    {
                        "record_type": "issue",
                        "document_id": document["document_id"],
                        "severity": issue["severity"],
                        "code": issue["code"],
                        "message": issue["message"],
                        "chunk_id": details.get("chunk_id", ""),
                        "details": json.dumps(details, ensure_ascii=False),
                    }
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--chunk-dir", type=Path, default=DEFAULT_CHUNK_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--csv-report", type=Path, default=DEFAULT_CSV_REPORT)
    args = parser.parse_args()

    source_files = sorted(args.input_dir.glob("*-llamaparse.json"))
    if not source_files:
        raise SystemExit(f"No LlamaParse JSON files found in {args.input_dir}")

    results = []
    for source_path in source_files:
        chunk_path = args.chunk_dir / source_path.name.replace(
            "-llamaparse.json", "-chunks.json"
        )
        if not chunk_path.is_file():
            results.append(
                {
                    "document_id": source_path.name.removesuffix("-llamaparse.json"),
                    "chunk_count": 0,
                    "error_count": 1,
                    "warning_count": 0,
                    "issues": [
                        {
                            "severity": "error",
                            "code": "missing_chunk_file",
                            "message": f"Chunk output not found: {chunk_path}",
                        }
                    ],
                }
            )
            continue
        source = json.loads(source_path.read_text(encoding="utf-8"))
        chunked = json.loads(chunk_path.read_text(encoding="utf-8"))
        results.append(validate_document(source, chunked))

    report = {
        "validator_version": "1.0",
        "source_directory": str(args.input_dir),
        "chunk_directory": str(args.chunk_dir),
        "document_count": len(results),
        "error_count": sum(result["error_count"] for result in results),
        "warning_count": sum(result["warning_count"] for result in results),
        "documents": results,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    args.csv_report.parent.mkdir(parents=True, exist_ok=True)
    write_csv_report(report, args.csv_report)
    print(
        f"Validated {len(results)} documents: "
        f"{report['error_count']} errors, {report['warning_count']} warnings."
    )
    print(f"Report: {args.report}")
    print(f"CSV report: {args.csv_report}")
    if report["error_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
