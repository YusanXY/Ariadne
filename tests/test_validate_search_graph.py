from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "validate_search_graph.py"
SPEC = importlib.util.spec_from_file_location("ariadne_validate_search_graph", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def parse_document(text: str):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "record.yaml"
        path.write_text(text, encoding="utf-8", newline="\n")
        return MODULE.load_yaml_subset(path)


class YamlSubsetSemanticsTest(unittest.TestCase):
    def test_uri_and_digest_sequence_items_remain_scalars(self) -> None:
        document = parse_document(
            "items:\n"
            "  - https://example.com/report\n"
            "  - sha256:abcdef\n"
        )
        self.assertEqual(
            document["items"],
            ["https://example.com/report", "sha256:abcdef"],
        )

    def test_inline_mapping_still_requires_a_separator(self) -> None:
        document = parse_document(
            "items:\n"
            "  - kind: profile\n"
            "    uri: https://example.com/profile\n"
        )
        self.assertEqual(
            document["items"],
            [{"kind": "profile", "uri": "https://example.com/profile"}],
        )

    def test_yaml_single_quote_escaping(self) -> None:
        document = parse_document("value: 'it''s valid'\n")
        self.assertEqual(document["value"], "it's valid")

    def test_backslash_is_literal_in_single_quotes(self) -> None:
        document = parse_document("value: 'a\\nb'\n")
        self.assertEqual(document["value"], r"a\nb")

    def test_search_graph_template_remains_valid(self) -> None:
        graph = MODULE.load_yaml_subset(ROOT / "assets" / "search-graph.template.yaml")
        self.assertEqual(MODULE.validate_graph(graph), [])

    def test_legacy_embedded_result_graph_remains_readable(self) -> None:
        graph = parse_document(
            "schema_version: \"1.0\"\n"
            "project_id: \"legacy\"\n"
            "baseline:\n"
            "  config: \"baseline/baseline-config.yaml\"\n"
            "  manifest: \"versions/baseline/version-manifest.yaml\"\n"
            "rounds:\n"
            "  - id: \"round-0\"\n"
            "    candidates:\n"
            "      - id: \"candidate-0\"\n"
            "        report: \"candidates/candidate-0/candidate-report.md\"\n"
            "        result:\n"
            "          artifacts:\n"
            "            - path: \"results/candidate-0.json\"\n"
        )
        self.assertEqual(MODULE.validate_graph(graph), [])


if __name__ == "__main__":
    unittest.main()
