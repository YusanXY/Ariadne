from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from init_optimization_workspace import initialize  # noqa: E402
from validate_search_graph import load_yaml_subset  # noqa: E402
from validate_workspace import validate_workspace  # noqa: E402


class WorkspaceRecordTest(unittest.TestCase):
    def test_all_yaml_assets_parse(self) -> None:
        for path in sorted((ROOT / "assets").glob("*.yaml")):
            with self.subTest(path=path.name):
                self.assertIsInstance(load_yaml_subset(path), dict)

    def test_initialized_workspace_obeys_ownership(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")
            self.assertEqual(validate_workspace(destination), [])

    def test_candidate_rejects_observation_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")
            candidate_dir = destination / "candidates" / "candidate-a"
            candidate_dir.mkdir()
            candidate_dir.joinpath("candidate.yaml").write_text(
                "schema_version: \"1.0\"\n"
                "record_kind: \"candidate\"\n"
                "project_id: \"record-test\"\n"
                "candidate_id: \"candidate-a\"\n"
                "observations: {}\n",
                encoding="utf-8",
                newline="\n",
            )
            errors = validate_workspace(destination)
            self.assertTrue(any("belongs to another record owner" in item for item in errors))

    def test_linked_project_records_are_valid(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")

            candidate_dir = destination / "candidates" / "candidate-a"
            candidate_dir.mkdir()
            candidate_dir.joinpath("candidate.yaml").write_text(
                "schema_version: \"1.0\"\n"
                "record_kind: \"candidate\"\n"
                "project_id: \"record-test\"\n"
                "candidate_id: \"candidate-a\"\n"
                "hypothesis: {}\n",
                encoding="utf-8",
                newline="\n",
            )

            version_dir = destination / "versions" / "version-a"
            version_dir.mkdir()
            version_dir.joinpath("version-manifest.yaml").write_text(
                "schema_version: \"1.0\"\n"
                "record_kind: \"version\"\n"
                "project_id: \"record-test\"\n"
                "version_id: \"version-a\"\n"
                "implementation: {}\n",
                encoding="utf-8",
                newline="\n",
            )

            experiment_dir = destination / "experiments" / "experiment-a"
            experiment_dir.mkdir()
            experiment_dir.joinpath("experiment.yaml").write_text(
                "schema_version: \"1.0\"\n"
                "record_kind: \"experiment\"\n"
                "project_id: \"record-test\"\n"
                "experiment_id: \"experiment-a\"\n"
                "subject:\n"
                "  candidate_id: \"candidate-a\"\n"
                "  baseline_version_id: \"baseline\"\n"
                "  candidate_version_id: \"version-a\"\n"
                "observations: {}\n",
                encoding="utf-8",
                newline="\n",
            )

            decision_dir = destination / "decisions" / "decision-a"
            decision_dir.mkdir()
            decision_dir.joinpath("decision.yaml").write_text(
                "schema_version: \"1.0\"\n"
                "record_kind: \"decision\"\n"
                "project_id: \"record-test\"\n"
                "decision_id: \"decision-a\"\n"
                "candidate_id: \"candidate-a\"\n"
                "evidence:\n"
                "  experiment_ids:\n"
                "    - \"experiment-a\"\n"
                "decision: {}\n",
                encoding="utf-8",
                newline="\n",
            )

            destination.joinpath("search/search-graph.yaml").write_text(
                "schema_version: \"2.0\"\n"
                "record_kind: \"search_graph\"\n"
                "project_id: \"record-test\"\n"
                "baseline:\n"
                "  config: \"baseline/baseline-config.yaml\"\n"
                "  version_manifest: \"versions/baseline/version-manifest.yaml\"\n"
                "rounds:\n"
                "  - id: \"round-a\"\n"
                "    candidates:\n"
                "      - id: \"candidate-a\"\n"
                "        record: \"candidates/candidate-a/candidate.yaml\"\n",
                encoding="utf-8",
                newline="\n",
            )

            self.assertEqual(validate_workspace(destination), [])


if __name__ == "__main__":
    unittest.main()
