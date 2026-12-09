#!/usr/bin/env python3
"""Create validated, heading-aware RAG chunks from LlamaParse v2 JSON."""

from __future__ import annotations

import argparse
import html
import json
import math
import re
from pathlib import Path
from typing import Any


DEFAULT_INPUT_DIR = Path(__file__).resolve().parent / "llamaparse"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "chunked"
DEFAULT_SOURCE_DIR = Path(__file__).resolve().parents[2] / "additional_official_sources"
PAGE_FURNITURE_TYPES = {"header", "footer"}
KNOWN_TYPES = {
    "heading",
    "text",
    "list",
    "table",
    "image",
    "code",
    "link",
    "header",
    "footer",
}
MAX_HEADING_LEVEL = 6
ALLOWED_TOKEN_OVERRUN_WARNINGS = {
    "one_or_more_list_items_exceed_max_tokens",
    "table_or_row_group_exceeds_max_tokens",
    "code_element_exceeds_max_tokens",
}


def estimate_tokens(text: str) -> int:
    """Estimate tokens until the production embedding model is selected."""
    if not text:
        return 0
    words = len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))
    char_estimate = math.ceil(len(text) / 4)
    return max(1, words, char_estimate)


def clean_inline_markup(text: str) -> str:
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</(?:p|div|li)\s*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    return html.unescape(text).strip()


def item_text(item: dict[str, Any]) -> str:
    value = item.get("md") or item.get("value") or ""
    if isinstance(value, list):
        value = "\n".join(str(part) for part in value)
    return clean_inline_markup(str(value))


def item_refs(item: dict[str, Any], page_number: int, item_index: int) -> list[dict[str, Any]]:
    return [
        {
            "page_number": page_number,
            "item_index": item_index,
            "type": item.get("type", "unknown"),
        }
    ]


def confidence_values(item: dict[str, Any]) -> list[float]:
    values = []
    for box in item.get("bbox") or []:
        confidence = box.get("confidence")
        if isinstance(confidence, (int, float)) and not isinstance(confidence, bool):
            values.append(float(confidence))
    return values


def split_text(text: str, max_tokens: int) -> list[str]:
    """Split oversized prose at paragraphs, then sentences, then word boundaries."""
    if estimate_tokens(text) <= max_tokens:
        return [text]

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    units: list[str] = []
    for paragraph in paragraphs or [text]:
        if estimate_tokens(paragraph) <= max_tokens:
            units.append(paragraph)
            continue
        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        current = ""
        for sentence in sentences:
            if estimate_tokens(sentence) > max_tokens:
                if current:
                    units.append(current)
                    current = ""
                words = sentence.split()
                word_part = ""
                for word in words:
                    candidate = f"{word_part} {word}".strip()
                    if word_part and estimate_tokens(candidate) > max_tokens:
                        units.append(word_part)
                        word_part = word
                    else:
                        word_part = candidate
                if word_part:
                    units.append(word_part)
                continue
            candidate = f"{current} {sentence}".strip()
            if current and estimate_tokens(candidate) > max_tokens:
                units.append(current)
                current = sentence
            else:
                current = candidate
        if current:
            units.append(current)
    return units


def markdown_table(rows: list[list[Any]]) -> str:
    if not rows:
        return ""
    cells = [[clean_inline_markup(str(cell)) for cell in row] for row in rows]
    width = max(len(row) for row in cells)
    cells = [row + [""] * (width - len(row)) for row in cells]
    header = cells[0]
    separator = ["---"] * width
    body = cells[1:]
    return "\n".join(
        ["| " + " | ".join(header) + " |", "| " + " | ".join(separator) + " |"]
        + ["| " + " | ".join(row) + " |" for row in body]
    )


def table_chunks(item: dict[str, Any], max_tokens: int) -> list[tuple[str, list[list[Any]]]]:
    rows = item.get("rows") or []
    if not rows:
        return [(item_text(item), [])]
    whole = markdown_table(rows)
    if estimate_tokens(whole) <= max_tokens:
        return [(item.get("md") or whole, rows)]

    header = rows[0]
    parts: list[tuple[str, list[list[Any]]]] = []
    current = [header]
    for row in rows[1:]:
        candidate = current + [row]
        if len(current) > 1 and estimate_tokens(markdown_table(candidate)) > max_tokens:
            parts.append((markdown_table(current), current))
            current = [header, row]
        else:
            current = candidate
    if len(current) > 1 or not parts:
        parts.append((markdown_table(current), current))
    return parts


def list_entries(item: dict[str, Any], depth: int = 0) -> list[tuple[int, bool, str]]:
    children = item.get("items") or []
    if children:
        entries: list[tuple[int, bool, str]] = []
        for child in children:
            text = item_text(child)
            if child.get("type") == "list":
                entries.extend(list_entries(child, depth + 1))
            elif text:
                entries.append((depth, bool(item.get("ordered")), text))
        return entries

    entries = []
    for line in item_text(item).splitlines():
        line = line.strip()
        if not line:
            continue
        match = re.match(r"^(?:(\d+)[.)]|[-*•])\s*(.*)$", line)
        if match:
            entries.append((depth, match.group(1) is not None, match.group(2)))
        else:
            entries.append((depth, bool(item.get("ordered")), line))
    return entries


def make_chunk(
    document_id: str,
    source_pdf: str,
    chunk_index: int,
    chunk_type: str,
    content: str,
    pages: list[int],
    section_details: list[dict[str, Any]],
    element_types: list[str],
    refs: list[dict[str, Any]],
    warnings: list[Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    section_details_copy = [dict(detail) for detail in section_details]
    chunk = {
        "chunk_id": f"{document_id}:{chunk_index:05d}",
        "document_id": document_id,
        "source_pdf": source_pdf,
        "chunk_type": chunk_type,
        "content": content.strip(),
        "token_count_estimate": estimate_tokens(content),
        "page_start": min(pages),
        "page_end": max(pages),
        "section_path": [detail["heading"] for detail in section_details_copy],
        "section_path_details": section_details_copy,
        "element_types": element_types,
        "element_refs": refs,
        "warnings": warnings or [],
    }
    if extra:
        chunk.update(extra)
    return chunk


def normalize_source_path(document_id: str, source_root: Path, source_name: str | None) -> str:
    candidates = [source_name, f"{document_id}.pdf"]
    for candidate in candidates:
        if candidate:
            matches = [
                path for path in source_root.rglob(Path(candidate).name) if path.is_file()
            ]
            if len(matches) == 1:
                return matches[0].relative_to(source_root).as_posix()
    matches = list(source_root.rglob(f"{document_id}.pdf"))
    if len(matches) == 1:
        return matches[0].relative_to(source_root).as_posix()
    return ""


def chunk_document(
    data: dict[str, Any],
    input_path: Path,
    source_root: Path,
    target_tokens: int,
    max_tokens: int,
) -> dict[str, Any]:
    document_id = input_path.name.removesuffix("-llamaparse.json")
    job = data.get("job") or {}
    source_pdf = normalize_source_path(document_id, source_root, job.get("name"))
    pages = (data.get("items") or {}).get("pages", [])
    output_chunks: list[dict[str, Any]] = []
    qa_flags: list[dict[str, Any]] = []
    heading_stack: list[dict[str, Any]] = []
    prose_buffer: list[dict[str, Any]] = []

    def section_details() -> list[dict[str, Any]]:
        return [dict(heading) for heading in heading_stack]

    def flush_prose() -> None:
        nonlocal prose_buffer
        while prose_buffer:
            current: list[dict[str, Any]] = []
            current_text = ""
            while prose_buffer:
                entry = prose_buffer[0]
                candidate = f"{current_text}\n\n{entry['text']}".strip()
                same_section = (
                    not current
                    or current[0]["section_path_details"] == entry["section_path_details"]
                )
                if current and (
                    not same_section or estimate_tokens(candidate) > max_tokens
                ):
                    break
                prose_buffer.pop(0)
                current.append(entry)
                current_text = candidate
                if estimate_tokens(current_text) >= target_tokens:
                    break

            source_types = list(
                dict.fromkeys(ref["type"] for entry in current for ref in entry["refs"])
            )
            refs = [ref for entry in current for ref in entry["refs"]]
            chunk_pages = [entry["page"] for entry in current]
            warnings = [warning for entry in current for warning in entry["warnings"]]
            output_chunks.append(
                make_chunk(
                    document_id,
                    source_pdf,
                    len(output_chunks) + 1,
                    "prose",
                    current_text,
                    chunk_pages,
                    current[0]["section_path_details"],
                    source_types,
                    refs,
                    warnings,
                    {
                        "confidence_estimate": min(
                            (value for entry in current for value in entry["confidences"]),
                            default=None,
                        )
                    },
                )
            )

    def append_prose(
        text: str,
        page_number: int,
        refs: list[dict[str, Any]],
        warnings: list[str] | None = None,
        confidences: list[float] | None = None,
    ) -> None:
        prose_buffer.append(
            {
                "text": text,
                "page": page_number,
                "refs": refs,
                "section_path_details": section_details(),
                "warnings": warnings or [],
                "confidences": confidences or [],
            }
        )
        if estimate_tokens("\n\n".join(entry["text"] for entry in prose_buffer)) >= target_tokens:
            flush_prose()

    for page in pages:
        page_number = int(page.get("page_number", 0))
        if not page.get("success", True):
            qa_flags.append({"page_number": page_number, "issue": "page_parse_failed"})
            continue

        for item_index, item in enumerate(page.get("items", [])):
            item_type = item.get("type", "unknown")
            refs = item_refs(item, page_number, item_index)
            labels = {box.get("label") for box in item.get("bbox") or []}
            text = item_text(item)

            if item_type in PAGE_FURNITURE_TYPES or labels.intersection(
                PAGE_FURNITURE_TYPES
            ):
                continue

            if item_type == "heading":
                heading_text = clean_inline_markup(
                    str(item.get("value") or text).lstrip("# ").strip()
                )
                original_level = item.get("level")
                if (
                    type(original_level) is not int
                    or not 1 <= original_level <= MAX_HEADING_LEVEL
                ):
                    issue = (
                        "missing_heading_level"
                        if "level" not in item or original_level is None
                        else "invalid_heading_level"
                    )
                    qa_flags.append(
                        {
                            "page_number": page_number,
                            "item_index": item_index,
                            "issue": issue,
                            "heading": heading_text,
                            "original_level": original_level,
                        }
                    )
                    if heading_text:
                        refs[0]["original_level"] = original_level
                        refs[0]["heading_level_status"] = issue
                        append_prose(
                            heading_text,
                            page_number,
                            refs,
                            ["heading_level_unavailable; retained as content"],
                            confidence_values(item),
                        )
                    continue

                if not heading_text:
                    qa_flags.append(
                        {
                            "page_number": page_number,
                            "item_index": item_index,
                            "issue": "empty_heading_text",
                            "original_level": original_level,
                        }
                    )
                    continue

                flush_prose()
                heading_stack = [
                    heading
                    for heading in heading_stack
                    if heading["original_level"] < original_level
                ]
                heading_stack.append(
                    {"heading": heading_text, "original_level": original_level}
                )
                continue

            if item_type in {"text", "link"} and text:
                for text_part in split_text(text, max_tokens):
                    append_prose(
                        text_part,
                        page_number,
                        refs,
                        ["source_text_split_to_respect_max_tokens"]
                        if len(text_part) < len(text)
                        else [],
                        confidence_values(item),
                    )
                continue

            if item_type == "list":
                flush_prose()
                entries = list_entries(item)
                if not entries:
                    qa_flags.append(
                        {
                            "page_number": page_number,
                            "item_index": item_index,
                            "issue": "empty_list",
                        }
                    )
                    continue
                groups: list[list[tuple[int, bool, str]]] = []
                group: list[tuple[int, bool, str]] = []
                for entry in entries:
                    candidate = "\n".join(part[2] for part in group + [entry])
                    if group and estimate_tokens(candidate) > max_tokens:
                        groups.append(group)
                        group = [entry]
                    else:
                        group.append(entry)
                if group:
                    groups.append(group)

                list_counters: dict[tuple[int, bool], int] = {}
                entry_lines = []
                for depth, ordered, entry_text in entries:
                    counter_key = (depth, ordered)
                    list_counters[counter_key] = list_counters.get(counter_key, 0) + 1
                    prefix = f"{list_counters[counter_key]}." if ordered else "-"
                    entry_lines.append(f"{'  ' * depth}{prefix} {entry_text}")
                line_index = 0
                for group_index, group_entries in enumerate(groups, 1):
                    content = "\n".join(
                        entry_lines[line_index : line_index + len(group_entries)]
                    )
                    line_index += len(group_entries)
                    warnings = []
                    if any(
                        estimate_tokens(entry[2]) > max_tokens
                        for entry in group_entries
                    ):
                        warnings.append("one_or_more_list_items_exceed_max_tokens")
                    output_chunks.append(
                        make_chunk(
                            document_id,
                            source_pdf,
                            len(output_chunks) + 1,
                            "list",
                            content,
                            [page_number],
                            section_details(),
                            ["list"],
                            refs,
                            warnings,
                            {
                                "ordered": bool(item.get("ordered")),
                                "list_part": group_index,
                                "list_parts": len(groups),
                            },
                        )
                    )
                continue

            if item_type == "table":
                flush_prose()
                concerns = item.get("parse_concerns") or []
                if concerns:
                    qa_flags.append(
                        {
                            "page_number": page_number,
                            "item_index": item_index,
                            "issue": "table_parse_concerns",
                            "details": concerns,
                        }
                    )
                parts = table_chunks(item, max_tokens)
                for part_index, (content, rows) in enumerate(parts, 1):
                    warnings = list(concerns)
                    if estimate_tokens(content) > max_tokens:
                        warnings.append("table_or_row_group_exceeds_max_tokens")
                    output_chunks.append(
                        make_chunk(
                            document_id,
                            source_pdf,
                            len(output_chunks) + 1,
                            "table",
                            content,
                            [page_number],
                            section_details(),
                            ["table"],
                            refs,
                            warnings,
                            {
                                "table_rows": rows,
                                "table_part": part_index,
                                "table_parts": len(parts),
                                "confidence_estimate": min(
                                    confidence_values(item), default=None
                                ),
                            },
                        )
                    )
                continue

            if item_type == "image":
                caption = clean_inline_markup(str(item.get("caption") or text))
                if caption:
                    append_prose(
                        f"Figure: {caption}",
                        page_number,
                        refs,
                        confidences=confidence_values(item),
                    )
                else:
                    qa_flags.append(
                        {
                            "page_number": page_number,
                            "item_index": item_index,
                            "issue": "image_without_caption_or_text",
                        }
                    )
                continue

            if item_type == "code":
                flush_prose()
                if text:
                    warnings = (
                        ["code_element_exceeds_max_tokens"]
                        if estimate_tokens(text) > max_tokens
                        else []
                    )
                    output_chunks.append(
                        make_chunk(
                            document_id,
                            source_pdf,
                            len(output_chunks) + 1,
                            "code",
                            text,
                            [page_number],
                            section_details(),
                            ["code"],
                            refs,
                            warnings,
                            {"language": item.get("language")},
                        )
                    )
                continue

            if item_type in PAGE_FURNITURE_TYPES:
                continue

            if text:
                flush_prose()
                qa_flags.append(
                    {
                        "page_number": page_number,
                        "item_index": item_index,
                        "issue": "unknown_item_type",
                        "type": item_type,
                    }
                )
                append_prose(
                    text,
                    page_number,
                    refs,
                    [f"unrecognized_element_type:{item_type}"],
                    confidence_values(item),
                )

    flush_prose()

    return {
        "schema_version": "1.1",
        "chunking": {
            "method": "heading-aware, type-aware shared pipeline with conservative heading levels",
            "target_tokens": target_tokens,
            "max_tokens": max_tokens,
            "token_count_method": "approximate",
            "token_count_note": (
                "Approximate character/word estimate; select the production embedding "
                "model tokenizer before indexing."
            ),
            "overlap": 0,
        },
        "document": {
            "document_id": document_id,
            "source_pdf": source_pdf,
            "source_job_id": job.get("id"),
            "source_page_count": len(pages),
            "source_status": job.get("status"),
        },
        "chunk_count": len(output_chunks),
        "chunks": output_chunks,
        "qa_flags": qa_flags,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--target-tokens", type=int, default=400)
    parser.add_argument("--max-tokens", type=int, default=500)
    args = parser.parse_args()
    if args.target_tokens < 1 or args.max_tokens < args.target_tokens:
        parser.error("--max-tokens must be >= --target-tokens, and both must be positive")

    files = sorted(args.input_dir.glob("*-llamaparse.json"))
    if not files:
        raise SystemExit(f"No LlamaParse JSON files found in {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for input_path in files:
        data = json.loads(input_path.read_text(encoding="utf-8"))
        chunked = chunk_document(
            data,
            input_path,
            args.source_dir,
            args.target_tokens,
            args.max_tokens,
        )
        output_path = args.output_dir / input_path.name.replace(
            "-llamaparse.json", "-chunks.json"
        )
        output_path.write_text(
            json.dumps(chunked, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        summary.append(
            {
                "document_id": chunked["document"]["document_id"],
                "source_pdf": chunked["document"]["source_pdf"],
                "pages": chunked["document"]["source_page_count"],
                "chunks": chunked["chunk_count"],
                "qa_flags": len(chunked["qa_flags"]),
                "output": output_path.name,
            }
        )
        print(
            f"{input_path.name}: {chunked['document']['source_page_count']} pages, "
            f"{chunked['chunk_count']} chunks, {len(chunked['qa_flags'])} QA flags"
        )

    summary_path = args.output_dir / "chunking-summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Processed {len(files)} documents into "
        f"{sum(row['chunks'] for row in summary)} chunks."
    )
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
