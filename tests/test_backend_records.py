from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from init_optimization_workspace import initialize  # noqa: E402
from scaffold_backend_record import scaffold_backend_record  # noqa: E402
from scaffold_compiler_record import scaffold  # noqa: E402
from validate_backend_workspace import validate_backend_workspace  # noqa: E402
from validate_workspace import validate_workspace  # noqa: E402


CREATED_AT = "2026-08-20T00:00:00Z"


def replace(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if old not in text:
        raise AssertionError(f"missing replacement source in {path}: {old!r}")
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


def install_asset(
    destination: Path,
    asset_name: str,
    relative_path: str,
    replacements: dict[str, str],
) -> Path:
    path = destination / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (ROOT / "assets" / asset_name).read_text(encoding="utf-8")
    text = text.replace("CHANGE_ME_PROJECT_ID", "backend-test")
    text = text.replace("1970-01-01T00:00:00Z", CREATED_AT)
    for old, new in replacements.items():
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


class BackendRecordTest(unittest.TestCase):
    def workspace(self, directory: str) -> Path:
        destination = Path(directory) / "workspace"
        initialize(destination, "backend-test", CREATED_AT)
        return destination

    def test_all_backend_scaffolds_validate_and_refuse_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = self.workspace(directory)
            scaffold_backend_record(destination, "target", "b300-node", None, None, CREATED_AT)
            scaffold_backend_record(destination, "framework", "sglang-0512", None, None, CREATED_AT)
            scaffold_backend_record(destination, "pattern", "flat-abi-launch", "0.1.0", None, CREATED_AT)
            scaffold_backend_record(destination, "capsule", "metadata-kernel", "0.1.0", None, CREATED_AT)
            scaffold_backend_record(destination, "task", "lower-moe", None, None, CREATED_AT)
            scaffold_backend_record(destination, "plan", "lower-moe-plan", None, None, CREATED_AT)
            scaffold_backend_record(destination, "result", "lower-moe-result", None, None, CREATED_AT)
            scaffold_backend_record(destination, "tuning-session", "moe-tuning", None, None, CREATED_AT)
            scaffold_backend_record(
                destination,
                "tuning-attempt",
                "attempt-001",
                None,
                "moe-tuning",
                CREATED_AT,
            )

            self.assertEqual(validate_backend_workspace(destination), [])
            with self.assertRaises(FileExistsError):
                scaffold_backend_record(destination, "target", "b300-node", None, None, CREATED_AT)

    def test_plan_rejects_operation_leak_and_strict_missing_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = self.workspace(directory)
            scaffold_backend_record(destination, "task", "lower-moe", None, None, CREATED_AT)
            task_path = destination / "backend/tasks/lower-moe/task.yaml"
            replace(task_path, "  operation_ids: []", '  operation_ids: ["op-a", "op-b"]')

            scaffold_backend_record(destination, "plan", "plan-a", None, None, CREATED_AT)
            plan_path = destination / "backend/plans/plan-a/plan.yaml"
            replace(plan_path, 'task_id: "CHANGE_ME_TASK_ID"', 'task_id: "lower-moe"')
            replace(plan_path, "    operation_ids: []", '    operation_ids: ["op-a", "op-extra"]')

            errors = validate_backend_workspace(destination)
            self.assertTrue(any("outside Task" in item and "op-extra" in item for item in errors))
            strict_errors = validate_backend_workspace(destination, strict=True)
            self.assertTrue(any("do not cover Task operations" in item and "op-b" in item for item in strict_errors))

    def test_lowered_result_cannot_claim_missing_realization(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = self.workspace(directory)
            scaffold_backend_record(destination, "result", "false-success", None, None, CREATED_AT)
            result_path = destination / "backend/results/false-success/result.yaml"
            replace(
                result_path,
                'status: "CHANGE_ME_lowered_lowering_blocked_target_ir_change_requested_or_contract_ambiguous"',
                'status: "lowered"',
            )

            errors = validate_backend_workspace(destination)
            self.assertTrue(any("lowered Result requires delivery.version_id" in item for item in errors))
            self.assertTrue(any("lowered Result requires delivery.realized_ir_id" in item for item in errors))
            self.assertTrue(any("contract_checks.target_to_realized_ir" in item for item in errors))

    def test_task_digest_and_operation_ids_are_checked_against_target_ir(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = self.workspace(directory)
            scaffold(destination, "ir", "target-ir", None, CREATED_AT)
            replace(
                destination / "ir/target-ir/manifest.yaml",
                'state: "CHANGE_ME_observed_target_realized_or_validated"',
                'state: "target"',
            )
            graph_path = destination / "ir/target-ir/graph.c3.mlir"
            graph_path.write_text(
                'module {\n  "c3.compute"() <{id = "real-op"}> : () -> ()\n}\n',
                encoding="utf-8",
                newline="\n",
            )
            scaffold_backend_record(destination, "task", "bad-slice", None, None, CREATED_AT)
            task_path = destination / "backend/tasks/bad-slice/task.yaml"
            replace(task_path, 'target_ir_id: "CHANGE_ME_TARGET_IR_ID"', 'target_ir_id: "target-ir"')
            replace(task_path, 'target_ir_digest: "CHANGE_ME_SHA256"', 'target_ir_digest: "sha256:wrong"')
            replace(task_path, "  operation_ids: []", '  operation_ids: ["ghost-op"]')

            errors = validate_backend_workspace(destination)
            self.assertTrue(any("does not match graph digest" in item for item in errors))
            self.assertTrue(any("ghost-op" in item and "absent from target IR" in item for item in errors))

    def test_lowered_result_rejects_plan_with_missing_provider(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = self.workspace(directory)
            scaffold_backend_record(destination, "task", "lower-moe", None, None, CREATED_AT)
            replace(
                destination / "backend/tasks/lower-moe/task.yaml",
                "  operation_ids: []",
                '  operation_ids: ["op-a"]',
            )
            scaffold_backend_record(destination, "plan", "plan-a", None, None, CREATED_AT)
            plan_path = destination / "backend/plans/plan-a/plan.yaml"
            replace(plan_path, 'task_id: "CHANGE_ME_TASK_ID"', 'task_id: "lower-moe"')
            replace(plan_path, "    operation_ids: []", '    operation_ids: ["op-a"]')
            scaffold_backend_record(destination, "result", "false-success", None, None, CREATED_AT)
            result_path = destination / "backend/results/false-success/result.yaml"
            replace(
                result_path,
                'status: "CHANGE_ME_lowered_lowering_blocked_target_ir_change_requested_or_contract_ambiguous"',
                'status: "lowered"',
            )
            replace(result_path, 'task_id: "CHANGE_ME_TASK_ID"', 'task_id: "lower-moe"')
            replace(result_path, 'plan_id: "CHANGE_ME_PLAN_ID"', 'plan_id: "plan-a"')

            errors = validate_backend_workspace(destination)
            self.assertTrue(any("unavailable partitions" in item for item in errors))

    def test_plan_parent_cycle_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = self.workspace(directory)
            scaffold_backend_record(destination, "plan", "plan-a", None, None, CREATED_AT)
            scaffold_backend_record(destination, "plan", "plan-b", None, None, CREATED_AT)
            replace(
                destination / "backend/plans/plan-a/plan.yaml",
                "parent_plan_id: null",
                'parent_plan_id: "plan-b"',
            )
            replace(
                destination / "backend/plans/plan-b/plan.yaml",
                "parent_plan_id: null",
                'parent_plan_id: "plan-a"',
            )

            errors = validate_backend_workspace(destination)
            self.assertTrue(any("backend lowering plan cycle" in item for item in errors))

    def test_attempt_dimension_must_be_declared_by_session(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = self.workspace(directory)
            scaffold_backend_record(destination, "tuning-session", "session-a", None, None, CREATED_AT)
            session_path = destination / "backend/tuning/session-a/session.yaml"
            replace(session_path, 'name: "CHANGE_ME_PARAMETER_NAME"', 'name: "tile_m"')

            scaffold_backend_record(
                destination, "tuning-attempt", "attempt-a", None, "session-a", CREATED_AT
            )
            attempt_path = destination / "backend/tuning/session-a/attempts/attempt-a/attempt.yaml"
            replace(attempt_path, "  changed_dimensions: []", '  changed_dimensions: ["cluster_x"]')
            replace(
                attempt_path,
                "  parameters: {}",
                "  parameters:\n    cluster_x: 2\n    host_sync: true",
            )

            errors = validate_backend_workspace(destination)
            self.assertTrue(any("cluster_x" in item and "outside the Session search space" in item for item in errors))
            self.assertTrue(any("host_sync" in item and "undeclared dimensions" in item for item in errors))

    def test_strict_required_reference_cannot_be_not_applicable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = self.workspace(directory)
            scaffold_backend_record(destination, "plan", "plan-a", None, None, CREATED_AT)
            replace(
                destination / "backend/plans/plan-a/plan.yaml",
                'task_id: "CHANGE_ME_TASK_ID"',
                'task_id: "NOT_APPLICABLE"',
            )

            errors = validate_backend_workspace(destination, strict=True)
            self.assertTrue(any("task_id must be a concrete" in item for item in errors))

    def test_malformed_attempt_parents_report_invalid_instead_of_crashing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = self.workspace(directory)
            scaffold_backend_record(
                destination, "tuning-session", "session-a", None, None, CREATED_AT
            )
            scaffold_backend_record(
                destination, "tuning-attempt", "attempt-a", None, "session-a", CREATED_AT
            )
            replace(
                destination / "backend/tuning/session-a/attempts/attempt-a/attempt.yaml",
                "parent_attempt_ids: []",
                "parent_attempt_ids: 1",
            )

            errors = validate_backend_workspace(destination)
            self.assertTrue(any("parent_attempt_ids must be a list" in item for item in errors))

    def test_attempt_evidence_must_measure_its_implementation_version(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = self.workspace(directory)
            install_asset(
                destination,
                "version-manifest.template.yaml",
                "versions/version-a/version-manifest.yaml",
                {"CHANGE_ME_VERSION_ID": "version-a"},
            )
            install_asset(
                destination,
                "version-manifest.template.yaml",
                "versions/version-b/version-manifest.yaml",
                {"CHANGE_ME_VERSION_ID": "version-b"},
            )
            experiment_path = install_asset(
                destination,
                "experiment.template.yaml",
                "experiments/experiment-b/experiment.yaml",
                {"CHANGE_ME_EXPERIMENT_ID": "experiment-b"},
            )
            replace(
                experiment_path,
                'baseline_version_id: "CHANGE_ME_BASELINE_VERSION_ID"',
                'baseline_version_id: "version-b"',
            )
            replace(
                experiment_path,
                'candidate_version_id: "CHANGE_ME_CANDIDATE_VERSION_ID"',
                'candidate_version_id: "version-b"',
            )
            scaffold_backend_record(destination, "plan", "plan-a", None, None, CREATED_AT)
            scaffold_backend_record(
                destination, "tuning-session", "session-a", None, None, CREATED_AT
            )
            replace(
                destination / "backend/tuning/session-a/session.yaml",
                'name: "CHANGE_ME_PARAMETER_NAME"',
                'name: "tile_m"',
            )
            scaffold_backend_record(
                destination, "tuning-attempt", "attempt-a", None, "session-a", CREATED_AT
            )
            attempt_path = destination / "backend/tuning/session-a/attempts/attempt-a/attempt.yaml"
            replace(attempt_path, "  changed_dimensions: []", '  changed_dimensions: ["tile_m"]')
            replace(attempt_path, "  parameters: {}", "  parameters:\n    tile_m: 64")
            replace(attempt_path, 'plan_id: "CHANGE_ME_PLAN_ID"', 'plan_id: "plan-a"')
            replace(
                attempt_path,
                'version_id: "CHANGE_ME_VERSION_ID_OR_NOT_APPLICABLE"',
                'version_id: "version-a"',
            )
            replace(attempt_path, "  experiment_ids: []", '  experiment_ids: ["experiment-b"]')
            replace(attempt_path, 'stage: "proposed"', 'stage: "measured"')

            errors = validate_backend_workspace(destination)
            self.assertTrue(any("does not measure implementation Version 'version-a'" in item for item in errors))

            expected_fingerprint = "sha256:" + "a" * 64
            wrong_fingerprint = "sha256:" + "b" * 64
            replace(
                experiment_path,
                'candidate_version_id: "version-b"',
                'candidate_version_id: "version-a"',
            )
            replace(
                experiment_path,
                'workload_fingerprint: "CHANGE_ME_SHA256"',
                f'workload_fingerprint: "{wrong_fingerprint}"',
            )
            replace(
                destination / "versions/version-a/version-manifest.yaml",
                'workload_fingerprint: "CHANGE_ME_SHA256"',
                f'workload_fingerprint: "{expected_fingerprint}"',
            )
            replace(
                destination / "backend/tuning/session-a/session.yaml",
                'workload_fingerprint: "CHANGE_ME_SHA256"',
                f'workload_fingerprint: "{expected_fingerprint}"',
            )

            contract_errors = validate_backend_workspace(destination)
            self.assertTrue(
                any(
                    "workload_fingerprint does not match the frozen implementation contract"
                    in item
                    for item in contract_errors
                )
            )

    def test_external_provider_requires_framework_declaration(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = self.workspace(directory)
            scaffold_backend_record(
                destination, "framework", "sglang-0512", None, None, CREATED_AT
            )
            scaffold_backend_record(destination, "task", "task-a", None, None, CREATED_AT)
            replace(
                destination / "backend/tasks/task-a/task.yaml",
                'framework_contract_id: "CHANGE_ME_FRAMEWORK_CONTRACT_ID"',
                'framework_contract_id: "sglang-0512"',
            )
            scaffold_backend_record(destination, "plan", "plan-a", None, None, CREATED_AT)
            plan_path = destination / "backend/plans/plan-a/plan.yaml"
            replace(plan_path, 'task_id: "CHANGE_ME_TASK_ID"', 'task_id: "task-a"')
            replace(plan_path, '      status: "missing"', '      status: "available"')
            replace(plan_path, '      kind: "missing"', '      kind: "external"')
            replace(
                plan_path,
                '      external_symbol: "NOT_APPLICABLE"',
                '      external_symbol: "unreviewed_symbol"',
            )

            errors = validate_backend_workspace(destination)
            self.assertTrue(any("is not declared by the Task Framework Contract" in item for item in errors))

            replace(
                destination / "backend/frameworks/sglang-0512/framework-contract.yaml",
                "external_symbols: []",
                "external_symbols: 1",
            )
            malformed_errors = validate_backend_workspace(destination)
            self.assertTrue(any("external_symbols must be a list" in item for item in malformed_errors))

    def test_malformed_cross_record_collections_do_not_crash(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = self.workspace(directory)
            scaffold(destination, "recipe", "recipe-a", "0.1.0", CREATED_AT)
            scaffold_backend_record(destination, "task", "task-a", None, None, CREATED_AT)
            scaffold_backend_record(
                destination, "tuning-session", "session-a", None, None, CREATED_AT
            )
            scaffold_backend_record(
                destination, "tuning-attempt", "attempt-a", None, "session-a", CREATED_AT
            )

            recipe_path = destination / "recipes/recipe-a/0.1.0/recipe.yaml"
            recipe_text = recipe_path.read_text(encoding="utf-8")
            obligation_start = recipe_text.index("backend_obligations:")
            obligation_end = recipe_text.index("\nextensions:", obligation_start)
            recipe_path.write_text(
                recipe_text[:obligation_start]
                + "backend_obligations: 1\n"
                + recipe_text[obligation_end + 1 :],
                encoding="utf-8",
                newline="\n",
            )
            task_path = destination / "backend/tasks/task-a/task.yaml"
            replace(task_path, 'recipe_id: "CHANGE_ME_RECIPE_ID"', 'recipe_id: "recipe-a"')
            replace(task_path, 'recipe_version: "CHANGE_ME_RECIPE_VERSION"', 'recipe_version: "0.1.0"')

            session_path = destination / "backend/tuning/session-a/session.yaml"
            session_text = session_path.read_text(encoding="utf-8")
            tunable_start = session_text.index("  tunable_parameters:")
            fixed_start = session_text.index("  fixed_decisions:", tunable_start)
            session_path.write_text(
                session_text[:tunable_start]
                + "  tunable_parameters: 1\n"
                + session_text[fixed_start:],
                encoding="utf-8",
                newline="\n",
            )

            errors = validate_backend_workspace(destination)
            self.assertTrue(any("referenced Recipe backend_obligations must be a list" in item for item in errors))
            self.assertTrue(any("tunable_parameters must be a list" in item for item in errors))

    def test_compiled_capsule_artifact_hashes_are_verified(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = self.workspace(directory)
            scaffold_backend_record(destination, "target", "b300", None, None, CREATED_AT)
            scaffold_backend_record(
                destination, "capsule", "kernel-a", "0.1.0", None, CREATED_AT
            )
            artifact_dir = destination / "artifacts"
            artifact_dir.mkdir()
            for name in ("kernel.cu", "kernel.bin", "kernel.disasm"):
                (artifact_dir / name).write_text(name, encoding="utf-8", newline="\n")
            capsule_path = destination / "backend/capsules/kernel-a/0.1.0/capsule.yaml"
            replace(capsule_path, 'maturity: "draft"', 'maturity: "compiled"')
            replace(
                capsule_path,
                'target_profile_id: "CHANGE_ME_TARGET_PROFILE_ID"',
                'target_profile_id: "b300"',
            )
            replace(capsule_path, 'path: "CHANGE_ME_SOURCE_ARTIFACT"', 'path: "artifacts/kernel.cu"')
            replace(capsule_path, 'path: "CHANGE_ME_CUBIN_OR_BINARY_ARTIFACT"', 'path: "artifacts/kernel.bin"')
            replace(capsule_path, 'path: "CHANGE_ME_DISASSEMBLY_ARTIFACT"', 'path: "artifacts/kernel.disasm"')
            replace(capsule_path, 'sha256: "CHANGE_ME_SHA256"', f'sha256: "{"0" * 64}"')

            errors = validate_backend_workspace(destination, strict=True)
            self.assertTrue(any("sha256 does not match artifact" in item for item in errors))

    def test_realized_result_closes_version_and_ir_backlinks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = self.workspace(directory)
            scaffold(destination, "ir", "target-ir", None, CREATED_AT)
            scaffold(destination, "ir", "realized-ir", None, CREATED_AT)
            replace(
                destination / "ir/target-ir/manifest.yaml",
                'state: "CHANGE_ME_observed_target_realized_or_validated"',
                'state: "target"',
            )
            realized_manifest = destination / "ir/realized-ir/manifest.yaml"
            replace(
                realized_manifest,
                'state: "CHANGE_ME_observed_target_realized_or_validated"',
                'state: "realized"',
            )
            replace(
                realized_manifest,
                'source_version_id: "CHANGE_ME_VERSION_ID_OR_NOT_APPLICABLE"',
                'source_version_id: "version-b"',
            )
            version_path = install_asset(
                destination,
                "version-manifest.template.yaml",
                "versions/version-a/version-manifest.yaml",
                {"CHANGE_ME_VERSION_ID": "version-a"},
            )
            install_asset(
                destination,
                "version-manifest.template.yaml",
                "versions/version-b/version-manifest.yaml",
                {"CHANGE_ME_VERSION_ID": "version-b"},
            )
            replace(
                version_path,
                'target_ir_id: "CHANGE_ME_IR_ID_OR_NOT_APPLICABLE"',
                'target_ir_id: "target-ir"',
            )
            replace(
                version_path,
                'realized_ir_id: "CHANGE_ME_IR_ID_OR_NOT_APPLICABLE"',
                'realized_ir_id: "realized-ir"',
            )
            scaffold_backend_record(destination, "task", "task-a", None, None, CREATED_AT)
            task_path = destination / "backend/tasks/task-a/task.yaml"
            replace(task_path, 'target_ir_id: "CHANGE_ME_TARGET_IR_ID"', 'target_ir_id: "target-ir"')
            replace(task_path, "  backend_obligation_ids: []", '  backend_obligation_ids: ["ob-a"]')
            scaffold_backend_record(destination, "plan", "plan-a", None, None, CREATED_AT)
            replace(
                destination / "backend/plans/plan-a/plan.yaml",
                'task_id: "CHANGE_ME_TASK_ID"',
                'task_id: "task-a"',
            )
            scaffold_backend_record(destination, "result", "result-a", None, None, CREATED_AT)
            result_path = destination / "backend/results/result-a/result.yaml"
            for old, new in {
                'status: "CHANGE_ME_lowered_lowering_blocked_target_ir_change_requested_or_contract_ambiguous"': 'status: "lowered"',
                'task_id: "CHANGE_ME_TASK_ID"': 'task_id: "task-a"',
                'plan_id: "CHANGE_ME_PLAN_ID"': 'plan_id: "plan-a"',
                'target_ir_id: "CHANGE_ME_TARGET_IR_ID"': 'target_ir_id: "target-ir"',
                'version_id: "CHANGE_ME_VERSION_ID_OR_NOT_APPLICABLE"': 'version_id: "version-a"',
                'realized_ir_id: "CHANGE_ME_REALIZED_IR_ID_OR_NOT_APPLICABLE"': 'realized_ir_id: "realized-ir"',
                'target_to_realized_ir: "not_run"': 'target_to_realized_ir: "passed"',
                'source_map: "not_run"': 'source_map: "passed"',
                'unsupported_modes_fail_closed: "not_run"': 'unsupported_modes_fail_closed: "passed"',
            }.items():
                replace(result_path, old, new)

            errors = validate_backend_workspace(destination)
            self.assertTrue(any("does not realize exactly the Task obligations" in item for item in errors))
            self.assertTrue(any("realized IR must link back" in item for item in errors))

    def test_result_status_payloads_are_exclusive(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = self.workspace(directory)
            scaffold_backend_record(destination, "result", "result-a", None, None, CREATED_AT)
            result_path = destination / "backend/results/result-a/result.yaml"
            replace(
                result_path,
                'status: "CHANGE_ME_lowered_lowering_blocked_target_ir_change_requested_or_contract_ambiguous"',
                'status: "lowering_blocked"',
            )
            replace(result_path, "blockers: []", 'blockers: ["missing capsule"]')
            replace(
                result_path,
                "target_ir_change_requests: []",
                'target_ir_change_requests: ["change semantics"]',
            )

            errors = validate_backend_workspace(destination)
            self.assertTrue(any("contains payloads" in item for item in errors))

    def test_session_closure_cannot_select_pending_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = self.workspace(directory)
            scaffold_backend_record(
                destination, "tuning-session", "session-a", None, None, CREATED_AT
            )
            scaffold_backend_record(
                destination, "tuning-attempt", "attempt-a", None, "session-a", CREATED_AT
            )
            session_path = destination / "backend/tuning/session-a/session.yaml"
            replace(session_path, 'status: "open"', 'status: "closed"')
            replace(
                session_path,
                'selected_attempt_id: "NOT_APPLICABLE"',
                'selected_attempt_id: "attempt-a"',
            )
            replace(
                session_path,
                'closure_reason: "NOT_APPLICABLE"',
                'closure_reason: "selected best known implementation"',
            )

            errors = validate_backend_workspace(destination)
            self.assertTrue(
                any("selected Attempt must have a non-pending disposition" in item for item in errors)
            )

    def test_misplaced_backend_yaml_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = self.workspace(directory)
            misplaced = destination / "backend/tasks/task-a/wrong.yaml"
            misplaced.parent.mkdir(parents=True, exist_ok=True)
            misplaced.write_text(
                'record_kind: "backend_lowering_task"\ntask_id: "task-a"\n',
                encoding="utf-8",
                newline="\n",
            )

            errors = validate_backend_workspace(destination, strict=True)
            self.assertTrue(any("unrecognized backend record path" in item for item in errors))

    def test_attempt_parent_cycle_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = self.workspace(directory)
            scaffold_backend_record(destination, "tuning-session", "session-a", None, None, CREATED_AT)
            scaffold_backend_record(
                destination, "tuning-attempt", "attempt-a", None, "session-a", CREATED_AT
            )
            scaffold_backend_record(
                destination, "tuning-attempt", "attempt-b", None, "session-a", CREATED_AT
            )
            replace(
                destination / "backend/tuning/session-a/attempts/attempt-a/attempt.yaml",
                "parent_attempt_ids: []",
                'parent_attempt_ids: ["attempt-b"]',
            )
            replace(
                destination / "backend/tuning/session-a/attempts/attempt-b/attempt.yaml",
                "parent_attempt_ids: []",
                'parent_attempt_ids: ["attempt-a"]',
            )

            errors = validate_backend_workspace(destination)
            self.assertTrue(any("backend tuning attempt cycle" in item for item in errors))

    def test_target_change_escalation_is_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = self.workspace(directory)
            scaffold_backend_record(destination, "tuning-session", "session-a", None, None, CREATED_AT)
            scaffold_backend_record(
                destination, "tuning-attempt", "attempt-a", None, "session-a", CREATED_AT
            )
            attempt_path = destination / "backend/tuning/session-a/attempts/attempt-a/attempt.yaml"
            replace(attempt_path, 'next_action: "continue_tuning"', 'next_action: "request_target_ir_change"')

            errors = validate_backend_workspace(destination)
            self.assertTrue(any("requires escalation.requested_target_ir_changes" in item for item in errors))

    def test_frontend_validator_remains_independent_of_backend_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = self.workspace(directory)
            invalid = destination / "backend/targets/broken/target-profile.yaml"
            invalid.parent.mkdir(parents=True, exist_ok=True)
            invalid.write_text("record_kind: wrong\n", encoding="utf-8", newline="\n")

            self.assertEqual(validate_workspace(destination), [])
            self.assertNotEqual(validate_backend_workspace(destination), [])

    def test_strict_blocked_lowering_and_proposed_tuning_chain_is_valid(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = self.workspace(directory)
            scaffold(destination, "recipe", "moe-recipe", "0.1.0", CREATED_AT)
            replace(
                destination / "recipes/moe-recipe/0.1.0/recipe.yaml",
                'obligation_id: "CHANGE_ME_BACKEND_OBLIGATION_ID"',
                'obligation_id: "realize-moe"',
            )
            scaffold(destination, "ir", "target-ir", None, CREATED_AT)
            replace(
                destination / "ir/target-ir/manifest.yaml",
                'state: "CHANGE_ME_observed_target_realized_or_validated"',
                'state: "target"',
            )
            graph_path = destination / "ir/target-ir/graph.c3.mlir"
            graph_path.write_text(
                'module {\n  "c3.compute"() <{id = "op-a"}> : () -> ()\n}\n',
                encoding="utf-8",
                newline="\n",
            )
            target_digest = f"sha256:{hashlib.sha256(graph_path.read_bytes()).hexdigest()}"

            scaffold_backend_record(destination, "target", "b300-node", None, None, CREATED_AT)
            target_path = destination / "backend/targets/b300-node/target-profile.yaml"
            replace(target_path, "  detection_commands: []", '  detection_commands: ["detect-target.txt"]')
            replace(target_path, "  evidence_artifacts: []", '  evidence_artifacts: ["target-profile.json"]')
            target_path.write_text(
                target_path.read_text(encoding="utf-8").replace("CHANGE_ME", "configured"),
                encoding="utf-8",
                newline="\n",
            )

            scaffold_backend_record(destination, "framework", "sglang-0512", None, None, CREATED_AT)
            framework_path = destination / "backend/frameworks/sglang-0512/framework-contract.yaml"
            framework = framework_path.read_text(encoding="utf-8")
            for field in ("source_anchors", "input_contracts", "output_contracts", "dependency_contracts"):
                framework = framework.replace(f"    {field}: []", f'    {field}: ["configured"]')
            for field in ("create", "enqueue", "graph_capture_and_replay", "destroy"):
                framework = framework.replace(f"  {field}: []", f'  {field}: ["configured"]')
            framework = framework.replace('  - mode: "CHANGE_ME_RUNTIME_MODE"', '  - mode: "decode"')
            framework = framework.replace('    support: "unknown"', '    support: "supported"')
            for field in ("framework_owns", "adapter_owns", "backend_owns"):
                framework = framework.replace(f"  {field}: []", f'  {field}: ["configured"]')
            framework = framework.replace(
                "compatibility_checks: []", 'compatibility_checks: ["signature check"]'
            )
            framework_path.write_text(
                framework.replace("CHANGE_ME", "configured"), encoding="utf-8", newline="\n"
            )

            scaffold_backend_record(destination, "task", "lower-moe", None, None, CREATED_AT)
            task_path = destination / "backend/tasks/lower-moe/task.yaml"
            task = task_path.read_text(encoding="utf-8")
            replacements = {
                'target_ir_id: "CHANGE_ME_TARGET_IR_ID"': 'target_ir_id: "target-ir"',
                'target_ir_digest: "CHANGE_ME_SHA256"': f'target_ir_digest: "{target_digest}"',
                "  operation_ids: []": '  operation_ids: ["op-a"]',
                'recipe_id: "CHANGE_ME_RECIPE_ID"': 'recipe_id: "moe-recipe"',
                'recipe_version: "CHANGE_ME_RECIPE_VERSION"': 'recipe_version: "0.1.0"',
                "  backend_obligation_ids: []": '  backend_obligation_ids: ["realize-moe"]',
                'target_profile_id: "CHANGE_ME_TARGET_PROFILE_ID"': 'target_profile_id: "b300-node"',
                'framework_contract_id: "CHANGE_ME_FRAMEWORK_CONTRACT_ID"': 'framework_contract_id: "sglang-0512"',
                "  runtime_modes: []": '  runtime_modes: ["decode"]',
                "  allowed_freedom: []": '  allowed_freedom: ["Choose implementation tile sizes."]',
            }
            for old, new in replacements.items():
                task = task.replace(old, new)
            for field in ("inputs", "outputs", "dependency_tokens", "buffer_and_memory_effects", "placement_and_progress_constraints"):
                task = task.replace(f"  {field}: []", f'  {field}: ["configured"]')
            for field in ("static", "differential", "runtime", "endpoint", "independent_review"):
                task = task.replace(f"  {field}: []", f'  {field}: ["configured"]')
            task_path.write_text(task.replace("CHANGE_ME", "configured"), encoding="utf-8", newline="\n")

            scaffold_backend_record(destination, "plan", "plan-a", None, None, CREATED_AT)
            plan_path = destination / "backend/plans/plan-a/plan.yaml"
            plan = plan_path.read_text(encoding="utf-8")
            for old, new in {
                'task_id: "CHANGE_ME_TASK_ID"': 'task_id: "lower-moe"',
                'target_ir_id: "CHANGE_ME_TARGET_IR_ID"': 'target_ir_id: "target-ir"',
                'target_ir_digest: "CHANGE_ME_SHA256"': f'target_ir_digest: "{target_digest}"',
                'target_profile_id: "CHANGE_ME_TARGET_PROFILE_ID"': 'target_profile_id: "b300-node"',
                'framework_contract_id: "CHANGE_ME_FRAMEWORK_CONTRACT_ID"': 'framework_contract_id: "sglang-0512"',
                "    operation_ids: []": '    operation_ids: ["op-a"]',
                'missing_capability: "CHANGE_ME_REQUIRED_CAPABILITY"': 'missing_capability: "metadata-kernel"',
            }.items():
                plan = plan.replace(old, new)
            for field in ("resource_lifecycle", "stream_and_event_schedule", "graph_capture_constraints"):
                plan = plan.replace(f"  {field}: []", f'  {field}: ["configured"]')
            plan_path.write_text(plan.replace("CHANGE_ME", "configured"), encoding="utf-8", newline="\n")

            scaffold_backend_record(destination, "result", "blocked-result", None, None, CREATED_AT)
            result_path = destination / "backend/results/blocked-result/result.yaml"
            result = result_path.read_text(encoding="utf-8")
            for old, new in {
                'status: "CHANGE_ME_lowered_lowering_blocked_target_ir_change_requested_or_contract_ambiguous"': 'status: "lowering_blocked"',
                'task_id: "CHANGE_ME_TASK_ID"': 'task_id: "lower-moe"',
                'plan_id: "CHANGE_ME_PLAN_ID"': 'plan_id: "plan-a"',
                'target_ir_id: "CHANGE_ME_TARGET_IR_ID"': 'target_ir_id: "target-ir"',
                'target_ir_digest: "CHANGE_ME_SHA256"': f'target_ir_digest: "{target_digest}"',
                'version_id: "CHANGE_ME_VERSION_ID_OR_NOT_APPLICABLE"': 'version_id: "NOT_APPLICABLE"',
                'realized_ir_id: "CHANGE_ME_REALIZED_IR_ID_OR_NOT_APPLICABLE"': 'realized_ir_id: "NOT_APPLICABLE"',
                "blockers: []": 'blockers: ["metadata-kernel Pattern is missing."]',
            }.items():
                result = result.replace(old, new)
            result_path.write_text(result, encoding="utf-8", newline="\n")

            scaffold_backend_record(destination, "tuning-session", "session-a", None, None, CREATED_AT)
            session_path = destination / "backend/tuning/session-a/session.yaml"
            session = session_path.read_text(encoding="utf-8")
            for old, new in {
                'task_id: "CHANGE_ME_TASK_ID"': 'task_id: "lower-moe"',
                'initial_plan_id: "CHANGE_ME_PLAN_ID"': 'initial_plan_id: "plan-a"',
                'target_ir_id: "CHANGE_ME_TARGET_IR_ID"': 'target_ir_id: "target-ir"',
                'target_ir_digest: "CHANGE_ME_SHA256"': f'target_ir_digest: "{target_digest}"',
                'target_profile_id: "CHANGE_ME_TARGET_PROFILE_ID"': 'target_profile_id: "b300-node"',
                'framework_contract_id: "CHANGE_ME_FRAMEWORK_CONTRACT_ID"': 'framework_contract_id: "sglang-0512"',
                'name: "CHANGE_ME_PARAMETER_NAME"': 'name: "tile_m"',
                "  required_checks_before_measurement: []": '  required_checks_before_measurement: ["differential correctness"]',
                "  accepted_conditions: []": '  accepted_conditions: ["user-defined threshold"]',
                "  stop_conditions: []": '  stop_conditions: ["marginal information is low"]',
            }.items():
                session = session.replace(old, new)
            session_path.write_text(
                session.replace("CHANGE_ME", "configured"), encoding="utf-8", newline="\n"
            )

            scaffold_backend_record(
                destination, "tuning-attempt", "attempt-a", None, "session-a", CREATED_AT
            )
            attempt_path = destination / "backend/tuning/session-a/attempts/attempt-a/attempt.yaml"
            attempt = attempt_path.read_text(encoding="utf-8")
            attempt = attempt.replace("  changed_dimensions: []", '  changed_dimensions: ["tile_m"]')
            attempt = attempt.replace("  parameters: {}", "  parameters:\n    tile_m: 64")
            attempt = attempt.replace('plan_id: "CHANGE_ME_PLAN_ID"', 'plan_id: "plan-a"')
            attempt = attempt.replace(
                'version_id: "CHANGE_ME_VERSION_ID_OR_NOT_APPLICABLE"',
                'version_id: "NOT_APPLICABLE"',
            )
            attempt_path.write_text(
                attempt.replace("CHANGE_ME", "configured"), encoding="utf-8", newline="\n"
            )

            self.assertEqual(validate_backend_workspace(destination, strict=True), [])


if __name__ == "__main__":
    unittest.main()
