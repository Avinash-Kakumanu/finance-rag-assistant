#!/usr/bin/env python3
"""Tests for conservative heading handling and chunk validation."""

from __future__ import annotations

import copy
import csv
import tempfile
import unittest
from pathlib import Path
from typing import Any

from chunk_llamaparse import chunk_document
from validate_chunks import validate_document, write_csv_report


class ChunkingTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.source_root = Path(self.temp_dir.name)
        (self.source_root / "guide.pdf").write_bytes(b"test")
        self.input_path = Path("guide-llamaparse.json")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def make_source(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "job": {
                "id": "test-job",
                "status": "COMPLETED",
                "name": "guide.pdf",
            },
            "items": {
                "pages": [
                    {
                        "page_number": 1,
                        "success": True,
                        "items": items,
                    }
                ]
            },
        }

    def chunk(self, source: dict[str, Any]) -> dict[str, Any]:
        return chunk_document(
            source,
            self.input_path,
            self.source_root,
            target_tokens=1,
            max_tokens=50,
        )

    @staticmethod
    def add_heading(
        text: str,
        level: Any = ...,
    ) -> dict[str, Any]:
        item = {"type": "heading", "value": text, "md": f"# {text}"}
        if level is not ...:
            item["level"] = level
        return item

    @staticmethod
    def add_text(text: str) -> dict[str, Any]:
        return {"type": "text", "value": text, "md": text}

    def test_valid_levels_skips_and_replacements_are_preserved(self) -> None:
        source = self.make_source(
            [
                self.add_heading("Root", 1),
                self.add_heading("Skipped Child", 3),
                self.add_text("under skipped child"),
                self.add_heading("Replacement Child", 3),
                self.add_text("under replacement"),
                self.add_heading("New Root", 1),
                self.add_text("under new root"),
            ]
        )
        chunks = self.chunk(source)["chunks"]
        by_content = {chunk["content"]: chunk for chunk in chunks}

        self.assertEqual(
            by_content["under skipped child"]["section_path"],
            ["Root", "Skipped Child"],
        )
        self.assertEqual(
            by_content["under skipped child"]["section_path_details"],
            [
                {"heading": "Root", "original_level": 1},
                {"heading": "Skipped Child", "original_level": 3},
            ],
        )
        self.assertEqual(
            by_content["under replacement"]["section_path"],
            ["Root", "Replacement Child"],
        )
        self.assertEqual(by_content["under new root"]["section_path"], ["New Root"])

    def test_unreliable_heading_levels_retain_context_and_original_metadata(self) -> None:
        source = self.make_source(
            [
                self.add_heading("Root", 1),
                self.add_heading("Child", 2),
                self.add_heading("Missing Level"),
                self.add_heading("Null Level", None),
                self.add_heading("String Level", "2"),
                self.add_heading("Zero Level", 0),
                self.add_heading("Negative Level", -1),
                self.add_heading("Too Deep Level", 7),
                self.add_heading("Boolean Level", True),
                self.add_text("body after unreliable headings"),
            ]
        )
        result = self.chunk(source)
        unreliable_chunks = [
            chunk for chunk in result["chunks"] if chunk["element_types"] == ["heading"]
        ]

        self.assertEqual(len(unreliable_chunks), 7)
        self.assertEqual(
            [chunk["content"] for chunk in unreliable_chunks],
            [
                "Missing Level",
                "Null Level",
                "String Level",
                "Zero Level",
                "Negative Level",
                "Too Deep Level",
                "Boolean Level",
            ],
        )
        for chunk in unreliable_chunks:
            self.assertEqual(chunk["section_path"], ["Root", "Child"])
            reference = chunk["element_refs"][0]
            self.assertIn("original_level", reference)
            self.assertIn(
                reference["heading_level_status"],
                {"missing_heading_level", "invalid_heading_level"},
            )
        self.assertEqual(
            result["chunks"][-1]["section_path"],
            ["Root", "Child"],
        )
        issues = [flag["issue"] for flag in result["qa_flags"]]
        self.assertEqual(issues.count("missing_heading_level"), 2)
        self.assertEqual(issues.count("invalid_heading_level"), 5)

    def test_heading_level_six_is_valid_and_seven_is_flagged_by_validator(self) -> None:
        source = self.make_source(
            [
                self.add_heading("Root", 1),
                self.add_heading("Deep but Valid", 6),
                self.add_text("inside valid H6"),
                self.add_heading("Out of Range", 7),
                self.add_text("retains valid H6 context"),
            ]
        )
        result = self.chunk(source)
        content_chunks = {
            chunk["content"]: chunk
            for chunk in result["chunks"]
            if chunk["content"] in {"inside valid H6", "Out of Range", "retains valid H6 context"}
        }

        self.assertEqual(
            content_chunks["inside valid H6"]["section_path_details"],
            [
                {"heading": "Root", "original_level": 1},
                {"heading": "Deep but Valid", "original_level": 6},
            ],
        )
        self.assertEqual(
            content_chunks["Out of Range"]["section_path"],
            ["Root", "Deep but Valid"],
        )
        self.assertEqual(
            content_chunks["retains valid H6 context"]["section_path"],
            ["Root", "Deep but Valid"],
        )
        validation = validate_document(source, result)
        self.assertEqual(validation["error_count"], 0, validation["issues"])
        self.assertEqual(validation["warning_count"], 0, validation["issues"])
        self.assertIn(
            {
                "page_number": 1,
                "item_index": 3,
                "issue": "invalid_heading_level",
                "heading": "Out of Range",
                "original_level": 7,
            },
            result["qa_flags"],
        )

    def test_ordinary_text_is_not_inferred_as_heading(self) -> None:
        result = chunk_document(
            self.make_source(
                [
                    self.add_text("A line that looks like a heading"),
                    self.add_text("ordinary paragraph"),
                ]
            ),
            self.input_path,
            self.source_root,
            target_tokens=400,
            max_tokens=500,
        )
        self.assertEqual(len(result["chunks"]), 1)
        self.assertEqual(result["chunks"][0]["section_path"], [])
        self.assertEqual(
            result["chunks"][0]["content"],
            "A line that looks like a heading\n\nordinary paragraph",
        )

    def test_content_before_first_heading_has_empty_path(self) -> None:
        result = self.chunk(
            self.make_source(
                [
                    self.add_text("introductory text"),
                    self.add_heading("First Reliable Heading", 2),
                    self.add_text("section text"),
                ]
            )
        )
        by_content = {chunk["content"]: chunk for chunk in result["chunks"]}
        self.assertEqual(by_content["introductory text"]["section_path"], [])
        self.assertEqual(
            by_content["section text"]["section_path"],
            ["First Reliable Heading"],
        )

    def test_page_boundary_preserves_heading_context_and_heading_flushes_prose(self) -> None:
        source = self.make_source(
            [
                self.add_heading("Section One", 1),
                self.add_text("first page"),
            ]
        )
        source["items"]["pages"].append(
            {
                "page_number": 2,
                "success": True,
                "items": [
                    self.add_text("second page"),
                    self.add_heading("Section Two", 1),
                    self.add_text("new section"),
                ],
            }
        )
        result = self.chunk(source)
        by_content = {chunk["content"]: chunk for chunk in result["chunks"]}
        self.assertEqual(by_content["first page"]["section_path"], ["Section One"])
        self.assertEqual(by_content["second page"]["section_path"], ["Section One"])
        self.assertEqual(by_content["new section"]["section_path"], ["Section Two"])

    def test_validator_accepts_consistent_chunks(self) -> None:
        source = self.make_source(
            [
                self.add_heading("Root", 1),
                self.add_text("body"),
            ]
        )
        result = self.chunk(source)
        validation = validate_document(source, result)
        self.assertEqual(validation["error_count"], 0, validation["issues"])

    def test_validator_reports_invalid_required_fields_and_path_mismatch(self) -> None:
        source = self.make_source(
            [
                self.add_heading("Root", 1),
                self.add_text("body"),
            ]
        )
        result = self.chunk(source)
        invalid = copy.deepcopy(result)
        invalid["chunks"][0]["content"] = ""
        invalid["chunks"][0]["section_path"] = ["Wrong"]
        invalid["chunks"][0]["section_path_details"] = [
            {"heading": "Wrong", "original_level": 1}
        ]
        invalid["chunks"][0]["token_count_estimate"] = 999
        validation = validate_document(source, invalid)
        codes = {issue["code"] for issue in validation["issues"]}

        self.assertIn("empty_chunk_content", codes)
        self.assertIn("token_count_mismatch", codes)
        self.assertIn("section_path_mismatch", codes)

    def test_csv_report_writes_document_summaries_and_issues(self) -> None:
        report = {
            "documents": [
                {
                    "document_id": "guide",
                    "chunk_count": 1,
                    "error_count": 0,
                    "warning_count": 1,
                    "issues": [
                        {
                            "severity": "warning",
                            "code": "token_limit_exception",
                            "message": "Chunk exceeds limit.",
                            "details": {"chunk_id": "guide:00001"},
                        }
                    ],
                }
            ]
        }
        output = Path(self.temp_dir.name) / "report.csv"
        write_csv_report(report, output)

        with output.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([row["record_type"] for row in rows], ["summary", "issue"])
        self.assertEqual(rows[1]["chunk_id"], "guide:00001")


if __name__ == "__main__":
    unittest.main()
