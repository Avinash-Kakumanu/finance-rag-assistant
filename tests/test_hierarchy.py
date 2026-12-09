#!/usr/bin/env python3
"""Tests for building section trees from existing chunks."""

from __future__ import annotations

import unittest
from typing import Any

from build_hierarchy import build_hierarchy, validate_hierarchy


def make_chunk(
    chunk_id: str,
    path: list[tuple[str, int]],
    page: int,
) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "section_path": [heading for heading, _ in path],
        "section_path_details": [
            {"heading": heading, "original_level": level}
            for heading, level in path
        ],
        "page_start": page,
        "page_end": page,
        "element_refs": [{"page_number": page, "item_index": 0, "type": "text"}],
    }


class HierarchyTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.chunked = {
            "document": {
                "document_id": "doc",
                "source_pdf": "guide.pdf",
                "source_page_count": 5,
            },
            "chunks": [
                make_chunk("doc:00001", [("A", 1), ("B", 2)], 1),
                make_chunk("doc:00002", [("A", 1), ("B", 2)], 2),
                make_chunk("doc:00003", [("A", 1), ("C", 2)], 3),
                make_chunk("doc:00004", [("A", 1), ("B", 2)], 4),
                make_chunk("doc:00005", [], 5),
            ],
        }

    def test_reuses_active_prefix_and_separates_reentered_section(self) -> None:
        hierarchy = build_hierarchy(self.chunked)
        nodes = hierarchy["hierarchy"]["nodes"]
        root = nodes[hierarchy["hierarchy"]["root_id"]]

        a_nodes = [nodes[node_id] for node_id in root["child_ids"]]
        self.assertEqual(len(a_nodes), 1)
        a_node = a_nodes[0]
        b_nodes = [
            nodes[node_id]
            for node_id in a_node["child_ids"]
            if nodes[node_id]["label"] == "B"
        ]
        c_nodes = [
            nodes[node_id]
            for node_id in a_node["child_ids"]
            if nodes[node_id]["label"] == "C"
        ]
        self.assertEqual(len(b_nodes), 2)
        self.assertEqual(len(c_nodes), 1)
        self.assertEqual(b_nodes[0]["chunk_ids"], ["doc:00001", "doc:00002"])
        self.assertEqual(b_nodes[1]["chunk_ids"], ["doc:00004"])
        self.assertEqual(root["chunk_ids"], ["doc:00005"])

    def test_every_chunk_appears_once_and_paths_match(self) -> None:
        hierarchy = build_hierarchy(self.chunked)
        self.assertEqual(validate_hierarchy(self.chunked, hierarchy), [])
        linked = [
            chunk_id
            for node in hierarchy["hierarchy"]["nodes"].values()
            for chunk_id in node["chunk_ids"]
        ]
        self.assertCountEqual(
            linked,
            [chunk["chunk_id"] for chunk in self.chunked["chunks"]],
        )

    def test_nodes_keep_pages_and_element_references(self) -> None:
        hierarchy = build_hierarchy(self.chunked)
        nodes = hierarchy["hierarchy"]["nodes"]
        a_node = next(
            node
            for node in nodes.values()
            if node["node_type"] == "section" and node["label"] == "A"
        )
        self.assertEqual((a_node["page_start"], a_node["page_end"]), (1, 4))
        self.assertEqual(len(a_node["source_refs"]), 0)
        b_node = next(
            node
            for node in nodes.values()
            if node["node_type"] == "section" and node["label"] == "B"
        )
        self.assertEqual(len(b_node["source_refs"]), 2)
        self.assertEqual(
            [reference["page_number"] for reference in b_node["source_refs"]],
            [1, 2],
        )


if __name__ == "__main__":
    unittest.main()
