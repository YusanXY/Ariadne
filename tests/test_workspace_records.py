from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from init_optimization_workspace import initialize  # noqa: E402
from scaffold_compiler_record import scaffold  # noqa: E402
from validate_search_graph import load_yaml_subset  # noqa: E402
from validate_workspace import validate_workspace  # noqa: E402


class WorkspaceRecordTest(unittest.TestCase):
    def test_all_yaml_assets_parse(self) -> None:
        for path in sorted((ROOT / "assets").glob("*.yaml")):
            with self.subTest(path=path.name):
                self.assertIsInstance(load_yaml_subset(path), dict)
        for path in sorted((ROOT / "references/examples").glob("*.yaml")):
            with self.subTest(path=path.name):
                self.assertIsInstance(load_yaml_subset(path), dict)

    def test_initialized_workspace_obeys_ownership(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")
            self.assertEqual(validate_workspace(destination), [])

    def test_strict_initialized_workspace_can_be_completed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")
            baseline_path = destination / "baseline/baseline-config.yaml"
            baseline = baseline_path.read_text(encoding="utf-8")
            baseline = baseline.replace("USER_MUST_CONFIGURE", "CONFIGURED")
            baseline = baseline.replace("CHANGE_ME", "configured")
            baseline_path.write_text(baseline, encoding="utf-8", newline="\n")

            version_path = destination / "versions/baseline/version-manifest.yaml"
            version = version_path.read_text(encoding="utf-8")
            for placeholder in (
                "CHANGE_ME_SOURCE_WORKTREE_OR_NOT_APPLICABLE",
                "CHANGE_ME_BRANCH_TAG_OR_NOT_APPLICABLE",
                "CHANGE_ME_IR_ID_OR_NOT_APPLICABLE",
            ):
                version = version.replace(placeholder, "NOT_APPLICABLE")
            version = version.replace("CHANGE_ME", "configured")
            version_path.write_text(version, encoding="utf-8", newline="\n")

            self.assertEqual(validate_workspace(destination, strict=True), [])

    def test_compiler_record_scaffolds_are_valid_and_refuse_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")

            scaffold(destination, "ir", "observed-ir", None, "2026-08-19T00:00:01Z")
            scaffold(destination, "observation", "host-gap", None, "2026-08-19T00:00:02Z")
            scaffold(destination, "primitive", "remove-host-wait", "0.1.0", "2026-08-19T00:00:03Z")
            scaffold(destination, "recipe", "localize-dispatch-control", "0.1.0", "2026-08-19T00:00:04Z")
            scaffold(destination, "experience", "host-gap-conclusion", None, "2026-08-19T00:00:05Z")

            self.assertEqual(validate_workspace(destination), [])
            with self.assertRaises(FileExistsError):
                scaffold(destination, "ir", "observed-ir", None, "2026-08-19T00:00:06Z")

    def test_recipe_available_step_requires_executable_primitive(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")
            scaffold(destination, "primitive", "remove-host-wait", "0.1.0", "2026-08-19T00:00:01Z")
            scaffold(destination, "recipe", "localize-dispatch-control", "0.1.0", "2026-08-19T00:00:02Z")

            recipe_path = destination / "recipes/localize-dispatch-control/0.1.0/recipe.yaml"
            recipe = recipe_path.read_text(encoding="utf-8")
            recipe = recipe.replace('status: "missing"', 'status: "available"', 1)
            recipe = recipe.replace(
                'primitive_id: "CHANGE_ME_PRIMITIVE_ID"',
                'primitive_id: "remove-host-wait"',
                1,
            )
            recipe_path.write_text(recipe, encoding="utf-8", newline="\n")

            errors = validate_workspace(destination)
            self.assertTrue(any("is not executable" in item for item in errors))

            primitive_path = destination / "primitives/remove-host-wait/0.1.0/primitive.yaml"
            primitive = primitive_path.read_text(encoding="utf-8")
            primitive = primitive.replace('status: "contract_only"', 'status: "executable"', 1)
            primitive = primitive.replace(
                'entrypoint: "CHANGE_ME_OR_NOT_APPLICABLE"',
                'entrypoint: "ariadne.passes.remove_host_wait"',
                1,
            )
            primitive_path.write_text(primitive, encoding="utf-8", newline="\n")
            self.assertEqual(validate_workspace(destination), [])

    def test_runtime_ir_requires_graph_and_experience_requires_narrative(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")
            scaffold(destination, "ir", "observed-ir", None, "2026-08-19T00:00:01Z")
            scaffold(destination, "experience", "one-conclusion", None, "2026-08-19T00:00:02Z")
            self.assertEqual(validate_workspace(destination), [])

            (destination / "ir/observed-ir/graph.c3.mlir").unlink()
            (destination / "experience/one-conclusion/conclusion.md").unlink()
            errors = validate_workspace(destination)
            self.assertTrue(any("IR graph does not exist" in item for item in errors))
            self.assertTrue(any("experience narrative does not exist" in item for item in errors))

    def test_observation_before_ir_reports_reference_error_without_crashing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")
            scaffold(destination, "observation", "host-gap", None, "2026-08-19T00:00:01Z")
            observation_path = destination / "observations/host-gap/observation.yaml"
            observation = observation_path.read_text(encoding="utf-8").replace(
                'ir_id: "CHANGE_ME_IR_ID"', 'ir_id: "missing-ir"'
            )
            observation_path.write_text(observation, encoding="utf-8", newline="\n")

            errors = validate_workspace(destination)
            self.assertTrue(any("unknown runtime_ir ID 'missing-ir'" in item for item in errors))

    def test_realized_and_validated_ir_require_realization_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")
            scaffold(destination, "ir", "realized-ir", None, "2026-08-19T00:00:01Z")
            manifest_path = destination / "ir/realized-ir/manifest.yaml"
            manifest = manifest_path.read_text(encoding="utf-8").replace(
                'state: "CHANGE_ME_observed_target_realized_or_validated"',
                'state: "realized"',
            )
            manifest_path.write_text(manifest, encoding="utf-8", newline="\n")

            errors = validate_workspace(destination)
            self.assertTrue(any("requires a concrete provenance.source_version_id" in item for item in errors))
            self.assertTrue(any("requires concrete source_map_artifacts" in item for item in errors))

            manifest = manifest.replace(
                'state: "realized"', 'state: "validated"'
            ).replace(
                'source_version_id: "CHANGE_ME_VERSION_ID_OR_NOT_APPLICABLE"',
                'source_version_id: "baseline"',
            )
            manifest_path.write_text(manifest, encoding="utf-8", newline="\n")
            errors = validate_workspace(destination)
            self.assertTrue(any("requires concrete source_map_artifacts" in item for item in errors))
            self.assertTrue(any("requires concrete validation experiment_ids" in item for item in errors))
            self.assertTrue(any("source Version must link back" in item for item in errors))

            manifest = manifest.replace(
                "  source_map_artifacts: []",
                '  source_map_artifacts: ["maps/missing-source-map.yaml"]',
            )
            manifest_path.write_text(manifest, encoding="utf-8", newline="\n")
            errors = validate_workspace(destination)
            self.assertTrue(any("artifact does not exist" in item for item in errors))

            source_map = destination / "maps/empty-source-map.yaml"
            source_map.parent.mkdir()
            source_map.touch()
            manifest = manifest.replace(
                "maps/missing-source-map.yaml", "maps/empty-source-map.yaml"
            )
            manifest_path.write_text(manifest, encoding="utf-8", newline="\n")
            errors = validate_workspace(destination, strict=True)
            self.assertTrue(any("artifact must not be empty" in item for item in errors))

    def test_record_identity_must_match_canonical_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")
            scaffold(destination, "ir", "ir-a", None, "2026-08-19T00:00:01Z")
            manifest_path = destination / "ir/ir-a/manifest.yaml"
            manifest = manifest_path.read_text(encoding="utf-8").replace(
                'ir_id: "ir-a"', 'ir_id: "ir-b"'
            )
            manifest_path.write_text(manifest, encoding="utf-8", newline="\n")

            errors = validate_workspace(destination)
            self.assertTrue(any("differs from directory 'ir-a'" in item for item in errors))
            self.assertTrue(any("canonical path 'ir/ir-b/graph.c3.mlir'" in item for item in errors))

    def test_recipe_contract_fields_are_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")
            scaffold(destination, "recipe", "incomplete-recipe", "0.1.0", "2026-08-19T00:00:01Z")
            recipe_path = destination / "recipes/incomplete-recipe/0.1.0/recipe.yaml"
            recipe = recipe_path.read_text(encoding="utf-8")
            recipe = recipe.replace('    purpose: "CHANGE_ME_WHY_THIS_STEP_IS_NEEDED"\n', '')
            recipe = recipe.replace('    parameters: {}\n', '')
            recipe = recipe.replace(
                '    expected_ir_effects:\n      - "CHANGE_ME_EXPECTED_OPERATION_EDGE_OR_EFFECT_CHANGE"\n',
                '',
            )
            start = recipe.index("validation_obligations:\n")
            end = recipe.index("extensions: {}\n")
            recipe = recipe[:start] + recipe[end:]
            recipe_path.write_text(recipe, encoding="utf-8", newline="\n")

            errors = validate_workspace(destination)
            self.assertTrue(any("pipeline[0].purpose" in item for item in errors))
            self.assertTrue(any("pipeline[0].parameters" in item for item in errors))
            self.assertTrue(any("pipeline[0].expected_ir_effects" in item for item in errors))
            self.assertTrue(any("validation_obligations must be a mapping" in item for item in errors))
            self.assertTrue(any("failure_handling must be a mapping" in item for item in errors))

    def test_strict_mode_rejects_draft_experience_without_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")
            scaffold(destination, "experience", "draft-conclusion", None, "2026-08-19T00:00:01Z")

            self.assertEqual(validate_workspace(destination), [])
            errors = validate_workspace(destination, strict=True)
            self.assertTrue(any("complete experience requires canonical evidence" in item for item in errors))

    def test_target_ir_requires_recipe_and_ordered_primitive_invocations(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")
            scaffold(destination, "ir", "target-ir", None, "2026-08-19T00:00:01Z")
            manifest_path = destination / "ir/target-ir/manifest.yaml"
            manifest = manifest_path.read_text(encoding="utf-8").replace(
                'state: "CHANGE_ME_observed_target_realized_or_validated"',
                'state: "target"',
            )
            manifest_path.write_text(manifest, encoding="utf-8", newline="\n")

            errors = validate_workspace(destination)
            self.assertTrue(any("target IR requires a concrete provenance.recipe" in item for item in errors))
            self.assertTrue(any("target IR requires ordered Primitive invocations" in item for item in errors))

            manifest = manifest.replace(
                "  derived_from_ir_ids: []",
                '  derived_from_ir_ids: ["target-ir"]',
            )
            manifest_path.write_text(manifest, encoding="utf-8", newline="\n")
            errors = validate_workspace(destination)
            self.assertTrue(any("IR cannot derive from itself" in item for item in errors))
            self.assertTrue(any("IR derivation cycle" in item for item in errors))

    def test_ir_state_cannot_be_not_applicable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")
            scaffold(destination, "ir", "bad-state", None, "2026-08-19T00:00:01Z")
            manifest_path = destination / "ir/bad-state/manifest.yaml"
            manifest = manifest_path.read_text(encoding="utf-8").replace(
                'state: "CHANGE_ME_observed_target_realized_or_validated"',
                'state: "NOT_APPLICABLE"',
            )
            manifest_path.write_text(manifest, encoding="utf-8", newline="\n")

            errors = validate_workspace(destination)
            self.assertTrue(any("ir.state must be one of" in item for item in errors))

    def test_scaffold_rolls_back_installed_record_when_workspace_is_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")
            candidate_dir = destination / "candidates/bad-candidate"
            candidate_dir.mkdir()
            candidate_dir.joinpath("candidate.yaml").write_text(
                'schema_version: "1.0"\nrecord_kind: "wrong"\nproject_id: "record-test"\n'
                'candidate_id: "bad-candidate"\n',
                encoding="utf-8",
                newline="\n",
            )

            with self.assertRaises(RuntimeError):
                scaffold(destination, "ir", "rolled-back-ir", None, "2026-08-19T00:00:01Z")
            self.assertFalse((destination / "ir/rolled-back-ir").exists())

    def test_scaffold_does_not_create_parent_before_baseline_is_readable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            destination.mkdir()

            with self.assertRaises(FileNotFoundError):
                scaffold(
                    destination,
                    "primitive",
                    "missing-baseline",
                    "0.1.0",
                    "2026-08-19T00:00:01Z",
                )
            self.assertFalse((destination / "primitives").exists())

    def test_ir_scanner_rejects_comment_only_ids_and_fake_anchors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")
            scaffold(destination, "ir", "comment-ir", None, "2026-08-19T00:00:01Z")
            graph_path = destination / "ir/comment-ir/graph.c3.mlir"
            graph_path.write_text('// id = "comment.only"\n', encoding="utf-8", newline="\n")
            scaffold(destination, "observation", "comment-anchor", None, "2026-08-19T00:00:02Z")
            observation_path = destination / "observations/comment-anchor/observation.yaml"
            observation = observation_path.read_text(encoding="utf-8")
            observation = observation.replace('ir_id: "CHANGE_ME_IR_ID"', 'ir_id: "comment-ir"')
            observation = observation.replace(
                '"CHANGE_ME_OPERATION_ID"', '"comment.only"'
            )
            observation_path.write_text(observation, encoding="utf-8", newline="\n")

            errors = validate_workspace(destination)
            self.assertTrue(any("unknown operation anchor 'comment.only'" in item for item in errors))
            strict_errors = validate_workspace(destination, strict=True)
            self.assertTrue(any("requires at least one operation with a stable ID" in item for item in strict_errors))

    def test_dependency_anchor_must_name_an_ssa_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")
            scaffold(destination, "ir", "observed-ir", None, "2026-08-19T00:00:01Z")
            scaffold(destination, "observation", "fake-edge", None, "2026-08-19T00:00:02Z")
            observation_path = destination / "observations/fake-edge/observation.yaml"
            observation = observation_path.read_text(encoding="utf-8")
            observation = observation.replace('ir_id: "CHANGE_ME_IR_ID"', 'ir_id: "observed-ir"')
            observation = observation.replace(
                "  dependency_ids: []",
                '  dependency_ids: ["%totally_fake_dependency"]',
            )
            observation_path.write_text(observation, encoding="utf-8", newline="\n")

            errors = validate_workspace(destination)
            self.assertTrue(any("unknown dependency anchor '%totally_fake_dependency'" in item for item in errors))

    def test_invalid_utf8_ir_is_a_validation_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")
            scaffold(destination, "ir", "invalid-utf8", None, "2026-08-19T00:00:01Z")
            (destination / "ir/invalid-utf8/graph.c3.mlir").write_bytes(b"\xff\xfe")

            errors = validate_workspace(destination, strict=True)
            self.assertTrue(any("cannot read UTF-8 text" in item for item in errors))

    def test_strict_rejects_not_applicable_primitive_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")
            scaffold(destination, "primitive", "na-contract", "0.1.0", "2026-08-19T00:00:01Z")
            primitive_path = destination / "primitives/na-contract/0.1.0/primitive.yaml"
            primitive = primitive_path.read_text(encoding="utf-8").replace(
                "CHANGE_ME", "NOT_APPLICABLE"
            )
            primitive_path.write_text(primitive, encoding="utf-8", newline="\n")

            errors = validate_workspace(destination, strict=True)
            self.assertTrue(any("complete Primitive requires ir_contract.match" in item for item in errors))

    def test_strict_experience_requires_applicability_narrative_and_non_ir_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")
            scaffold(destination, "ir", "evidence-ir", None, "2026-08-19T00:00:01Z")
            scaffold(destination, "experience", "weak-conclusion", None, "2026-08-19T00:00:02Z")
            experience_path = destination / "experience/weak-conclusion/experience.yaml"
            experience = experience_path.read_text(encoding="utf-8")
            start = experience.index("applicability:\n")
            end = experience.index("references:\n")
            experience = experience[:start] + experience[end:]
            experience = experience.replace(
                "  ir_ids: []", '  ir_ids: ["evidence-ir"]'
            )
            experience_path.write_text(experience, encoding="utf-8", newline="\n")
            (destination / "experience/weak-conclusion/conclusion.md").write_text(
                "", encoding="utf-8", newline="\n"
            )

            errors = validate_workspace(destination, strict=True)
            self.assertTrue(any("applicability must be a mapping" in item for item in errors))
            self.assertTrue(any("complete experience requires canonical evidence" in item for item in errors))
            self.assertTrue(any("narrative must contain concrete content" in item for item in errors))

    def test_strict_rejects_empty_canonical_evidence_records(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")

            experiment_dir = destination / "experiments/empty-experiment"
            experiment_dir.mkdir()
            experiment_dir.joinpath("experiment.yaml").write_text(
                'schema_version: "1.0"\nrecord_kind: "experiment"\n'
                'project_id: "record-test"\nexperiment_id: "empty-experiment"\n'
                "subject: {}\n",
                encoding="utf-8",
                newline="\n",
            )
            decision_dir = destination / "decisions/empty-decision"
            decision_dir.mkdir()
            decision_dir.joinpath("decision.yaml").write_text(
                'schema_version: "1.0"\nrecord_kind: "decision"\n'
                'project_id: "record-test"\ndecision_id: "empty-decision"\n'
                'candidate_id: "CHANGE_ME_CANDIDATE_ID"\nevidence:\n  experiment_ids: []\n',
                encoding="utf-8",
                newline="\n",
            )

            errors = validate_workspace(destination, strict=True)
            self.assertTrue(any("complete experiment requires contract mapping" in item for item in errors))
            self.assertTrue(any("complete experiment requires execution mapping" in item for item in errors))
            self.assertTrue(any("complete experiment requires observations mapping" in item for item in errors))
            self.assertTrue(any("complete decision requires experiment evidence" in item for item in errors))
            self.assertTrue(any("complete decision requires decision mapping" in item for item in errors))

    def test_strict_experiment_status_without_results_is_not_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")
            experiment_dir = destination / "experiments/status-only"
            experiment_dir.mkdir()
            experiment_dir.joinpath("experiment.yaml").write_text(
                'schema_version: "1.0"\nrecord_kind: "experiment"\n'
                'project_id: "record-test"\nexperiment_id: "status-only"\n'
                "subject:\n  candidate_id: \"NOT_APPLICABLE\"\n"
                '  baseline_version_id: "baseline"\n  candidate_version_id: "baseline"\n'
                "contract:\n  baseline_config: \"baseline/baseline-config.yaml\"\n"
                '  contract_snapshot: "contracts/status-only.yaml"\n'
                '  workload_fingerprint: "sha256:abc"\n  comparison_kind: "correctness"\n'
                "execution:\n  commands: [\"commands/status-only.txt\"]\n"
                "  environment_artifacts: []\n  warmup_policy: \"none\"\n"
                "  measured_repetition_policy: \"one\"\n"
                "  comparison_order_or_pairing: \"not_applicable\"\n"
                "observations:\n  correctness:\n    status: \"passed\"\n"
                "    metrics: {}\n    raw_artifacts: []\n"
                "  performance:\n    status: \"not_run\"\n    raw_samples: []\n"
                "    statistics: {}\n    raw_artifacts: []\n  profiles: []\n"
                "interpretation:\n  summary: \"No result payload was retained.\"\n"
                "  limitations: []\n",
                encoding="utf-8",
                newline="\n",
            )

            errors = validate_workspace(destination, strict=True)
            self.assertTrue(any("with canonical evidence" in item for item in errors))
            self.assertTrue(any("contract.contract_snapshot[0] artifact does not exist" in item for item in errors))
            self.assertTrue(any("execution.commands[0] artifact does not exist" in item for item in errors))

    def test_observation_experiment_must_measure_ir_source_version(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")
            scaffold(destination, "ir", "observed-ir", None, "2026-08-19T00:00:01Z")
            manifest_path = destination / "ir/observed-ir/manifest.yaml"
            manifest = manifest_path.read_text(encoding="utf-8")
            manifest = manifest.replace(
                'state: "CHANGE_ME_observed_target_realized_or_validated"',
                'state: "observed"',
            ).replace(
                'source_version_id: "CHANGE_ME_VERSION_ID_OR_NOT_APPLICABLE"',
                'source_version_id: "baseline"',
            )
            manifest_path.write_text(manifest, encoding="utf-8", newline="\n")

            unrelated_dir = destination / "versions/unrelated"
            unrelated_dir.mkdir()
            unrelated_dir.joinpath("version-manifest.yaml").write_text(
                'schema_version: "1.0"\nrecord_kind: "version"\n'
                'project_id: "record-test"\nversion_id: "unrelated"\n',
                encoding="utf-8",
                newline="\n",
            )
            experiment_dir = destination / "experiments/unrelated-experiment"
            experiment_dir.mkdir()
            experiment_dir.joinpath("experiment.yaml").write_text(
                'schema_version: "1.0"\nrecord_kind: "experiment"\n'
                'project_id: "record-test"\nexperiment_id: "unrelated-experiment"\n'
                "subject:\n  candidate_id: \"NOT_APPLICABLE\"\n"
                '  baseline_version_id: "unrelated"\n'
                '  candidate_version_id: "unrelated"\n',
                encoding="utf-8",
                newline="\n",
            )
            scaffold(destination, "observation", "wrong-version", None, "2026-08-19T00:00:02Z")
            observation_path = destination / "observations/wrong-version/observation.yaml"
            observation = observation_path.read_text(encoding="utf-8")
            observation = observation.replace('ir_id: "CHANGE_ME_IR_ID"', 'ir_id: "observed-ir"')
            observation = observation.replace(
                "  experiment_ids: []",
                '  experiment_ids: ["unrelated-experiment"]',
            )
            observation_path.write_text(observation, encoding="utf-8", newline="\n")

            errors = validate_workspace(destination, strict=True)
            self.assertTrue(
                any("does not measure IR source Version 'baseline'" in item for item in errors)
            )

    def test_recipe_call_must_supply_declared_primitive_parameters(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "workspace"
            initialize(destination, "record-test", "2026-08-19T00:00:00Z")
            scaffold(destination, "primitive", "tile-pass", "0.1.0", "2026-08-19T00:00:01Z")
            primitive_path = destination / "primitives/tile-pass/0.1.0/primitive.yaml"
            primitive = primitive_path.read_text(encoding="utf-8")
            primitive = primitive.replace(
                "  parameters: []",
                "  parameters:\n"
                '    - name: "tile_size"\n'
                "      required: true\n"
                '      description: "Physical tile size."',
            ).replace('status: "contract_only"', 'status: "executable"').replace(
                'entrypoint: "CHANGE_ME_OR_NOT_APPLICABLE"',
                'entrypoint: "ariadne.passes.tile"',
            )
            primitive_path.write_text(primitive, encoding="utf-8", newline="\n")
            scaffold(destination, "recipe", "tile-recipe", "0.1.0", "2026-08-19T00:00:02Z")
            recipe_path = destination / "recipes/tile-recipe/0.1.0/recipe.yaml"
            recipe = recipe_path.read_text(encoding="utf-8")
            recipe = recipe.replace('status: "missing"', 'status: "available"', 1)
            recipe = recipe.replace(
                'primitive_id: "CHANGE_ME_PRIMITIVE_ID"', 'primitive_id: "tile-pass"', 1
            )
            recipe_path.write_text(recipe, encoding="utf-8", newline="\n")

            errors = validate_workspace(destination)
            self.assertTrue(any("missing required Primitive parameters ['tile_size']" in item for item in errors))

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
