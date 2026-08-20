#!/usr/bin/env python3
"""Validate Ariadne's backend lowering handoff and tuning records."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Optional

from validate_search_graph import YamlSubsetError, _safe_relative_path, load_yaml_subset


RECORD_SPECS = {
    "backend_target_profile": {
        "pattern": "backend/targets/*/target-profile.yaml",
        "id_field": "target_profile_id",
    },
    "backend_framework_contract": {
        "pattern": "backend/frameworks/*/framework-contract.yaml",
        "id_field": "framework_contract_id",
    },
    "backend_lowering_pattern": {
        "pattern": "backend/patterns/*/*/pattern.yaml",
        "id_field": "pattern_id",
        "version_field": "pattern_version",
    },
    "backend_kernel_capsule": {
        "pattern": "backend/capsules/*/*/capsule.yaml",
        "id_field": "capsule_id",
        "version_field": "capsule_version",
    },
    "backend_lowering_task": {
        "pattern": "backend/tasks/*/task.yaml",
        "id_field": "task_id",
    },
    "backend_lowering_plan": {
        "pattern": "backend/plans/*/plan.yaml",
        "id_field": "plan_id",
    },
    "backend_lowering_result": {
        "pattern": "backend/results/*/result.yaml",
        "id_field": "result_id",
    },
    "backend_tuning_session": {
        "pattern": "backend/tuning/*/session.yaml",
        "id_field": "session_id",
    },
    "backend_tuning_attempt": {
        "pattern": "backend/tuning/*/attempts/*/attempt.yaml",
        "id_field": "attempt_id",
    },
}

FORBIDDEN_TOP_LEVEL_FIELDS = {
    "backend_target_profile": {"measurements", "metrics", "performance", "decision"},
    "backend_framework_contract": {"measurements", "metrics", "performance", "decision"},
    "backend_lowering_pattern": {"measurements", "metrics", "performance", "speedup", "decision"},
    "backend_kernel_capsule": {"measurements", "metrics", "raw_samples", "profiles", "decision"},
    "backend_lowering_task": {"implementation", "measurements", "performance", "decision"},
    "backend_lowering_plan": {"measurements", "metrics", "performance", "decision"},
    "backend_lowering_result": {"measurements", "metrics", "raw_samples", "performance", "decision"},
    "backend_tuning_session": {"measurements", "metrics", "raw_samples", "decision"},
    "backend_tuning_attempt": {"measurements", "metrics", "raw_samples", "profiles"},
}

RESULT_STATUSES = {
    "lowered",
    "lowering_blocked",
    "target_ir_change_requested",
    "contract_ambiguous",
}
PATTERN_MATURITIES = {"draft", "compiled", "differential_validated", "runtime_validated", "certified_lowering", "deprecated"}
PATTERN_IMPLEMENTATION_STATUSES = {"contract_only", "executable", "deprecated"}
AVAILABLE_PATTERN_MATURITIES = {
    "compiled",
    "differential_validated",
    "runtime_validated",
    "certified_lowering",
}
ATTEMPT_STAGES = {"proposed", "compiled", "differential_validated", "runtime_validated", "measured"}
ATTEMPT_DISPOSITIONS = {"pending", "advance", "retain", "dominated", "invalid", "inconclusive", "stop"}
ATTEMPT_FAILURE_CLASSES = {"none", "compile", "static_contract", "semantic", "runtime", "performance", "environment", "measurement"}
ATTEMPT_NEXT_ACTIONS = {"continue_tuning", "revise_lowering_plan", "request_target_ir_change", "stop", "none"}
ARTIFACT_DIGEST_RE = re.compile(r"(?:sha256:)?[0-9a-fA-F]{64}")
IR_OPERATION_ID_RE = re.compile(r'\bid\s*=\s*"([^"\\]+)"')


def _is_placeholder(value: Any) -> bool:
    return isinstance(value, str) and ("CHANGE_ME" in value or "NOT_APPLICABLE" in value)


def _incomplete_paths(value: Any, prefix: str = "") -> list[str]:
    paths: list[str] = []
    if isinstance(value, str) and "CHANGE_ME" in value:
        paths.append(prefix or "<root>")
    elif isinstance(value, dict):
        for key, item in value.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            paths.extend(_incomplete_paths(item, child))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            paths.extend(_incomplete_paths(item, f"{prefix}[{index}]"))
    return paths


def _concrete(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and not _is_placeholder(value)


def _has_concrete_content(value: Any) -> bool:
    if isinstance(value, str):
        return _concrete(value)
    if isinstance(value, dict):
        return any(_has_concrete_content(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_concrete_content(item) for item in value)
    return value is not None


def _require_mapping(value: Any, location: str, errors: list[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        errors.append(f"{location} must be a mapping")
        return {}
    return value


def _require_list(value: Any, location: str, errors: list[str]) -> list[Any]:
    if not isinstance(value, list):
        errors.append(f"{location} must be a list")
        return []
    return value


def _list_or_empty(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _require_string(value: Any, location: str, errors: list[str]) -> None:
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{location} must be a non-empty string")


def _require_concrete(value: Any, location: str, errors: list[str]) -> None:
    if not _concrete(value):
        errors.append(f"{location} must be a concrete non-placeholder string")


def _load_document(path: Path, root: Path, expected_kind: str, errors: list[str]) -> Optional[dict[str, Any]]:
    location = path.relative_to(root).as_posix()
    try:
        document = load_yaml_subset(path)
    except (OSError, YamlSubsetError) as exc:
        errors.append(f"{location}: {exc}")
        return None
    if not isinstance(document, dict):
        errors.append(f"{location}: record root must be a mapping")
        return None
    if document.get("record_kind") != expected_kind:
        errors.append(
            f"{location}: record_kind must be {expected_kind!r}, got {document.get('record_kind')!r}"
        )
    _require_string(document.get("schema_version"), f"{location}: schema_version", errors)
    _require_string(document.get("project_id"), f"{location}: project_id", errors)
    for field in sorted(FORBIDDEN_TOP_LEVEL_FIELDS.get(expected_kind, set())):
        if field in document:
            errors.append(f"{location}: {field!r} belongs to another record owner")
    return document


def _check_path_identity(kind: str, path: Path, record: dict[str, Any], root: Path, errors: list[str]) -> None:
    parts = path.relative_to(root).parts
    location = path.relative_to(root).as_posix()
    spec = RECORD_SPECS[kind]
    id_field = spec["id_field"]
    if kind == "backend_tuning_attempt":
        valid = len(parts) == 6 and parts[0] == "backend" and parts[1] == "tuning" and parts[3] == "attempts" and parts[5] == "attempt.yaml"
        if not valid:
            errors.append(f"{location}: attempt must use backend/tuning/<session-id>/attempts/<attempt-id>/attempt.yaml")
            return
        if record.get("session_id") != parts[2]:
            errors.append(f"{location}: session_id {record.get('session_id')!r} differs from directory {parts[2]!r}")
        if record.get(id_field) != parts[4]:
            errors.append(f"{location}: {id_field} {record.get(id_field)!r} differs from directory {parts[4]!r}")
        return

    directories = {
        "backend_target_profile": ("targets", "target-profile.yaml"),
        "backend_framework_contract": ("frameworks", "framework-contract.yaml"),
        "backend_lowering_task": ("tasks", "task.yaml"),
        "backend_lowering_plan": ("plans", "plan.yaml"),
        "backend_lowering_result": ("results", "result.yaml"),
        "backend_tuning_session": ("tuning", "session.yaml"),
    }
    if kind in directories:
        directory, filename = directories[kind]
        valid = len(parts) == 4 and parts[:2] == ("backend", directory) and parts[3] == filename
        if not valid:
            errors.append(f"{location}: record must use backend/{directory}/<{id_field}>/{filename}")
            return
        if record.get(id_field) != parts[2]:
            errors.append(f"{location}: {id_field} {record.get(id_field)!r} differs from directory {parts[2]!r}")
        return

    directory = "patterns" if kind == "backend_lowering_pattern" else "capsules"
    filename = "pattern.yaml" if kind == "backend_lowering_pattern" else "capsule.yaml"
    version_field = spec["version_field"]
    valid = len(parts) == 5 and parts[:2] == ("backend", directory) and parts[4] == filename
    if not valid:
        errors.append(f"{location}: record must use backend/{directory}/<{id_field}>/<{version_field}>/{filename}")
        return
    if record.get(id_field) != parts[2]:
        errors.append(f"{location}: {id_field} {record.get(id_field)!r} differs from directory {parts[2]!r}")
    if record.get(version_field) != parts[3]:
        errors.append(f"{location}: {version_field} {record.get(version_field)!r} differs from directory {parts[3]!r}")


def _load_external_records(root: Path) -> dict[str, dict[str, dict[str, Any]]]:
    external: dict[str, dict[str, dict[str, Any]]] = {
        "runtime_ir": {},
        "recipe": {},
        "version": {},
        "experiment": {},
    }
    specs = (
        ("runtime_ir", "ir/*/manifest.yaml", "ir_id", None),
        ("recipe", "recipes/*/*/recipe.yaml", "recipe_id", "recipe_version"),
        ("version", "versions/*/version-manifest.yaml", "version_id", None),
        ("experiment", "experiments/*/experiment.yaml", "experiment_id", None),
    )
    for kind, pattern, id_field, version_field in specs:
        for path in sorted(root.glob(pattern)):
            try:
                record = load_yaml_subset(path)
            except (OSError, YamlSubsetError):
                continue
            if not isinstance(record, dict):
                continue
            record_id = record.get(id_field)
            version = record.get(version_field) if version_field else None
            if not isinstance(record_id, str) or not record_id.strip():
                continue
            key = f"{record_id}@{version}" if version_field and isinstance(version, str) else record_id
            external[kind][key] = record
    return external


def _reference(value: Any, kind: str, location: str, indexes: dict[str, dict[str, Any]], errors: list[str]) -> Optional[dict[str, Any]]:
    _require_string(value, location, errors)
    if not _concrete(value):
        return None
    record = indexes[kind].get(value)
    if record is None:
        errors.append(f"{location} references unknown {kind} {value!r}")
    return record


def _versioned_reference(value: Any, id_field: str, version_field: str, kind: str, location: str, indexes: dict[str, dict[str, Any]], errors: list[str]) -> Optional[dict[str, Any]]:
    ref = _require_mapping(value, location, errors)
    record_id = ref.get(id_field)
    version = ref.get(version_field)
    _require_string(record_id, f"{location}.{id_field}", errors)
    _require_string(version, f"{location}.{version_field}", errors)
    if not (_concrete(record_id) and _concrete(version)):
        return None
    key = f"{record_id}@{version}"
    record = indexes[kind].get(key)
    if record is None:
        errors.append(f"{location} references unknown {kind} {key!r}")
    return record


def _reference_list(values: Any, kind: str, location: str, indexes: dict[str, dict[str, Any]], errors: list[str]) -> None:
    for index, value in enumerate(_require_list(values, location, errors)):
        _reference(value, kind, f"{location}[{index}]", indexes, errors)


def _experiment_reference_list(
    values: Any,
    location: str,
    indexes: dict[str, dict[str, Any]],
    errors: list[str],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index, value in enumerate(_require_list(values, location, errors)):
        record = _reference(value, "experiment", f"{location}[{index}]", indexes, errors)
        if record is not None:
            records.append(record)
    return records


def _require_experiments_measure_version(
    records: list[dict[str, Any]],
    version_id: Any,
    location: str,
    errors: list[str],
    expected_baseline_config: Any = None,
    expected_workload_fingerprint: Any = None,
) -> None:
    for record in records:
        subject = record.get("subject", {})
        measured_versions = (
            subject.get("baseline_version_id"),
            subject.get("candidate_version_id"),
        ) if isinstance(subject, dict) else ()
        if _concrete(version_id) and version_id not in measured_versions:
            errors.append(
                f"{location}: Experiment {record.get('experiment_id')!r} does not measure "
                f"implementation Version {version_id!r}"
            )
        contract = record.get("contract", {})
        for field, expected in (
            ("baseline_config", expected_baseline_config),
            ("workload_fingerprint", expected_workload_fingerprint),
        ):
            if (
                _concrete(expected)
                and (not isinstance(contract, dict) or contract.get(field) != expected)
            ):
                errors.append(
                    f"{location}: Experiment {record.get('experiment_id')!r} {field} "
                    "does not match the frozen implementation contract"
                )


def _capsule_reference_list(values: Any, location: str, indexes: dict[str, dict[str, Any]], errors: list[str]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index, value in enumerate(_require_list(values, location, errors)):
        record = _versioned_reference(
            value,
            "capsule_id",
            "capsule_version",
            "backend_kernel_capsule",
            f"{location}[{index}]",
            indexes,
            errors,
        )
        if record is not None:
            records.append(record)
    return records


def _strip_line_comment(line: str) -> str:
    in_string = False
    escaped = False
    for index, char in enumerate(line):
        if escaped:
            escaped = False
            continue
        if char == "\\" and in_string:
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if char == "/" and not in_string and index + 1 < len(line) and line[index + 1] == "/":
            return line[:index]
    return line


def _target_ir_graph_facts(
    record: dict[str, Any],
    root: Path,
    location: str,
    errors: list[str],
) -> Optional[tuple[str, set[str]]]:
    ir = record.get("ir")
    graph = ir.get("graph") if isinstance(ir, dict) else None
    if not isinstance(graph, str) or not graph.strip() or _is_placeholder(graph):
        errors.append(f"{location}: target IR has no concrete graph path")
        return None
    problem = _safe_relative_path(graph)
    if problem:
        errors.append(f"{location}: target IR graph path {problem}: {graph!r}")
        return None
    graph_path = root.joinpath(*Path(graph).parts)
    if not graph_path.is_file():
        errors.append(f"{location}: target IR graph does not exist: {graph!r}")
        return None
    try:
        payload = graph_path.read_bytes()
        text = payload.decode("utf-8")
    except (OSError, UnicodeError) as exc:
        errors.append(f"{location}: cannot read target IR graph {graph!r}: {exc}")
        return None
    digest = f"sha256:{hashlib.sha256(payload).hexdigest()}"
    code = "\n".join(_strip_line_comment(line) for line in text.splitlines())
    operation_ids = set(IR_OPERATION_ID_RE.findall(code))
    return digest, operation_ids


def _validate_hashed_artifacts(
    values: Any,
    location: str,
    root: Path,
    errors: list[str],
    strict: bool,
) -> list[Any]:
    artifacts = _require_list(values, location, errors)
    for index, value in enumerate(artifacts):
        artifact = _require_mapping(value, f"{location}[{index}]", errors)
        path = artifact.get("path")
        digest = artifact.get("sha256")
        _require_string(path, f"{location}[{index}].path", errors)
        _require_string(digest, f"{location}[{index}].sha256", errors)
        if strict:
            _require_concrete(path, f"{location}[{index}].path", errors)
            if not _concrete(digest) or ARTIFACT_DIGEST_RE.fullmatch(digest) is None:
                errors.append(f"{location}[{index}].sha256 must be a SHA-256 digest")
            if _concrete(path):
                problem = _safe_relative_path(path)
                if problem:
                    errors.append(f"{location}[{index}].path {problem}: {path!r}")
                else:
                    artifact_path = root.joinpath(*Path(path).parts)
                    if not artifact_path.is_file():
                        errors.append(f"{location}[{index}].path does not exist: {path!r}")
                    elif _concrete(digest) and ARTIFACT_DIGEST_RE.fullmatch(digest):
                        try:
                            actual = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
                        except OSError as exc:
                            errors.append(f"{location}[{index}].path cannot be read: {exc}")
                        else:
                            declared = digest.split(":", 1)[-1].lower()
                            if declared != actual:
                                errors.append(
                                    f"{location}[{index}].sha256 does not match artifact {path!r}"
                                )
    return artifacts


def _validate_target(record: dict[str, Any], location: str, errors: list[str], strict: bool) -> None:
    identity = _require_mapping(record.get("identity"), f"{location}: identity", errors)
    software = _require_mapping(record.get("software"), f"{location}: software", errors)
    compiler = _require_mapping(software.get("compiler"), f"{location}: software.compiler", errors)
    capabilities = _require_mapping(record.get("capabilities"), f"{location}: capabilities", errors)
    reproducibility = _require_mapping(record.get("reproducibility"), f"{location}: reproducibility", errors)
    for field in ("vendor", "product_family", "detected_device_name", "architecture", "device_count"):
        _require_string(identity.get(field), f"{location}: identity.{field}", errors)
    for field in ("driver", "toolkit"):
        _require_string(software.get(field), f"{location}: software.{field}", errors)
    for field in ("name", "version", "target"):
        _require_string(compiler.get(field), f"{location}: software.compiler.{field}", errors)
    for field in ("instruction_targets", "memory_constraints", "communication_constraints"):
        _require_list(capabilities.get(field), f"{location}: capabilities.{field}", errors)
    for field in ("detection_commands", "evidence_artifacts"):
        values = _require_list(reproducibility.get(field), f"{location}: reproducibility.{field}", errors)
        if strict and not _has_concrete_content(values):
            errors.append(f"{location}: complete Target Profile requires reproducibility.{field}")


def _validate_framework(record: dict[str, Any], location: str, errors: list[str], strict: bool) -> None:
    framework = _require_mapping(record.get("framework"), f"{location}: framework", errors)
    adapter = _require_mapping(record.get("adapter"), f"{location}: adapter", errors)
    plugin_abi = _require_mapping(record.get("runtime_plugin_abi"), f"{location}: runtime_plugin_abi", errors)
    methods = _require_list(plugin_abi.get("methods"), f"{location}: runtime_plugin_abi.methods", errors)
    for prefix in ("supports(", "create(", "enqueue(", "destroy("):
        if not any(isinstance(item, str) and item.startswith(prefix) for item in methods):
            errors.append(f"{location}: runtime_plugin_abi.methods requires {prefix[:-1]}")
    parameter_abi = _require_mapping(
        plugin_abi.get("kernel_parameter_abi"),
        f"{location}: runtime_plugin_abi.kernel_parameter_abi",
        errors,
    )
    if parameter_abi.get("representation") != "flat_pointers_shapes_strides_and_pod":
        errors.append(
            f"{location}: runtime_plugin_abi.kernel_parameter_abi.representation must be "
            "'flat_pointers_shapes_strides_and_pod'"
        )
    _require_list(
        parameter_abi.get("forbidden_framework_types"),
        f"{location}: runtime_plugin_abi.kernel_parameter_abi.forbidden_framework_types",
        errors,
    )
    external_symbols = _require_list(
        record.get("external_symbols"), f"{location}: external_symbols", errors
    )
    concrete_symbols = [value for value in external_symbols if _concrete(value)]
    if len(concrete_symbols) != len(set(concrete_symbols)):
        errors.append(f"{location}: external_symbols contains duplicates")
    for field in ("name", "version", "repository", "revision"):
        _require_string(framework.get(field), f"{location}: framework.{field}", errors)
    for field in ("adapter_id", "abi_version", "selection_path", "entrypoint", "fallback_policy"):
        _require_string(adapter.get(field), f"{location}: adapter.{field}", errors)
    if _concrete(adapter.get("fallback_policy")) and adapter.get("fallback_policy") != "fail_closed":
        errors.append(f"{location}: adapter.fallback_policy must be 'fail_closed'")
    boundaries = _require_list(record.get("boundaries"), f"{location}: boundaries", errors)
    for index, value in enumerate(boundaries):
        boundary = _require_mapping(value, f"{location}: boundaries[{index}]", errors)
        _require_string(boundary.get("boundary_id"), f"{location}: boundaries[{index}].boundary_id", errors)
        _require_string(boundary.get("scope"), f"{location}: boundaries[{index}].scope", errors)
        for field in ("source_anchors", "input_contracts", "output_contracts", "dependency_contracts"):
            items = _require_list(boundary.get(field), f"{location}: boundaries[{index}].{field}", errors)
            if strict and not _has_concrete_content(items):
                errors.append(f"{location}: complete Framework Contract requires boundaries[{index}].{field}")
    lifecycle = _require_mapping(record.get("lifecycle"), f"{location}: lifecycle", errors)
    for field in ("create", "enqueue", "graph_capture_and_replay", "destroy"):
        items = _require_list(lifecycle.get(field), f"{location}: lifecycle.{field}", errors)
        if strict and not _has_concrete_content(items):
            errors.append(f"{location}: complete Framework Contract requires lifecycle.{field}")
    modes = _require_list(record.get("mode_matrix"), f"{location}: mode_matrix", errors)
    mode_names: set[str] = set()
    for index, value in enumerate(modes):
        mode = _require_mapping(value, f"{location}: mode_matrix[{index}]", errors)
        name = mode.get("mode")
        support = mode.get("support")
        _require_string(name, f"{location}: mode_matrix[{index}].mode", errors)
        if _concrete(name):
            if name in mode_names:
                errors.append(f"{location}: duplicate runtime mode {name!r}")
            mode_names.add(name)
        if not _is_placeholder(support) and support not in {"supported", "unsupported", "unknown"}:
            errors.append(f"{location}: mode_matrix[{index}].support must be supported, unsupported, or unknown")
        _require_list(mode.get("constraints"), f"{location}: mode_matrix[{index}].constraints", errors)
    if strict and not modes:
        errors.append(f"{location}: complete Framework Contract requires mode_matrix")
    ownership = _require_mapping(record.get("ownership"), f"{location}: ownership", errors)
    for field in ("framework_owns", "adapter_owns", "backend_owns"):
        values = _require_list(ownership.get(field), f"{location}: ownership.{field}", errors)
        if strict and not _has_concrete_content(values):
            errors.append(f"{location}: complete Framework Contract requires ownership.{field}")
    checks = _require_list(record.get("compatibility_checks"), f"{location}: compatibility_checks", errors)
    if strict and not _has_concrete_content(checks):
        errors.append(f"{location}: complete Framework Contract requires compatibility_checks")


def _validate_pattern(record: dict[str, Any], location: str, errors: list[str], strict: bool) -> None:
    identity = _require_mapping(record.get("identity"), f"{location}: identity", errors)
    input_contract = _require_mapping(record.get("input_contract"), f"{location}: input_contract", errors)
    applicability = _require_mapping(record.get("applicability"), f"{location}: applicability", errors)
    lowering = _require_mapping(record.get("lowering"), f"{location}: lowering", errors)
    maturity = identity.get("maturity")
    status = identity.get("implementation_status")
    if not _is_placeholder(maturity) and maturity not in PATTERN_MATURITIES:
        errors.append(f"{location}: identity.maturity must be one of {sorted(PATTERN_MATURITIES)}")
    if not _is_placeholder(status) and status not in PATTERN_IMPLEMENTATION_STATUSES:
        errors.append(f"{location}: identity.implementation_status must be one of {sorted(PATTERN_IMPLEMENTATION_STATUSES)}")
    if maturity in {"compiled", "differential_validated", "runtime_validated", "certified_lowering"} and status != "executable":
        errors.append(f"{location}: {maturity} Pattern must have executable implementation_status")
    if maturity == "deprecated" and status != "deprecated":
        errors.append(f"{location}: deprecated Pattern must have deprecated implementation_status")
    for field in ("name", "summary", "maturity", "implementation_status", "output_kind"):
        _require_string(identity.get(field), f"{location}: identity.{field}", errors)
    for field in ("dialect", "dialect_version"):
        _require_string(input_contract.get(field), f"{location}: input_contract.{field}", errors)
    for field in ("operation_families", "match_conditions", "reject_conditions"):
        values = _require_list(input_contract.get(field), f"{location}: input_contract.{field}", errors)
        if strict and not _has_concrete_content(values):
            errors.append(f"{location}: complete Pattern requires input_contract.{field}")
    for field in ("target_requirements", "framework_requirements", "shape_envelope"):
        _require_list(applicability.get(field), f"{location}: applicability.{field}", errors)
    if lowering.get("deterministic") is not True:
        errors.append(f"{location}: lowering.deterministic must be true")
    _require_string(lowering.get("emitted_abi"), f"{location}: lowering.emitted_abi", errors)
    for field in ("effects", "preserved_semantics", "fail_closed_conditions"):
        values = _require_list(lowering.get(field), f"{location}: lowering.{field}", errors)
        if strict and not _has_concrete_content(values):
            errors.append(f"{location}: complete Pattern requires lowering.{field}")
    if status == "executable":
        _require_concrete(lowering.get("entrypoint"), f"{location}: lowering.entrypoint", errors)
    proof = _require_mapping(record.get("proof_obligations"), f"{location}: proof_obligations", errors)
    tests = _require_mapping(record.get("tests"), f"{location}: tests", errors)
    for field in ("static", "differential", "runtime"):
        values = _require_list(proof.get(field), f"{location}: proof_obligations.{field}", errors)
        if strict and not _has_concrete_content(values):
            errors.append(f"{location}: complete Pattern requires proof_obligations.{field}")
    for field in ("positive", "negative", "composition"):
        values = _require_list(tests.get(field), f"{location}: tests.{field}", errors)
        if strict and not _has_concrete_content(values):
            errors.append(f"{location}: complete Pattern requires tests.{field}")


def _validate_capsule(record: dict[str, Any], location: str, indexes: dict[str, dict[str, Any]], root: Path, errors: list[str], strict: bool) -> None:
    identity = _require_mapping(record.get("identity"), f"{location}: identity", errors)
    maturity = identity.get("maturity")
    if not _is_placeholder(maturity) and maturity not in PATTERN_MATURITIES:
        errors.append(f"{location}: identity.maturity must be one of {sorted(PATTERN_MATURITIES)}")
    _reference(identity.get("target_profile_id"), "backend_target_profile", f"{location}: identity.target_profile_id", indexes, errors)
    semantic = _require_mapping(record.get("semantic_contract"), f"{location}: semantic_contract", errors)
    _require_string(semantic.get("ir_slice_signature"), f"{location}: semantic_contract.ir_slice_signature", errors)
    for field in ("operation_families", "memory_effects", "dependency_and_sync_effects", "numerical_contract"):
        values = _require_list(semantic.get(field), f"{location}: semantic_contract.{field}", errors)
        if strict and not _has_concrete_content(values):
            errors.append(f"{location}: complete Capsule requires semantic_contract.{field}")
    abi = _require_mapping(record.get("abi"), f"{location}: abi", errors)
    _require_string(abi.get("version"), f"{location}: abi.version", errors)
    for field in ("inputs", "outputs", "parameters", "alignment_requirements"):
        _require_list(abi.get(field), f"{location}: abi.{field}", errors)
    envelope = _require_mapping(record.get("support_envelope"), f"{location}: support_envelope", errors)
    for field in ("dtypes", "shapes", "layouts", "rank_counts", "unsupported_conditions"):
        values = _require_list(envelope.get(field), f"{location}: support_envelope.{field}", errors)
        if strict and not _has_concrete_content(values):
            errors.append(f"{location}: complete Capsule requires support_envelope.{field}")
    implementation = _require_mapping(record.get("implementation"), f"{location}: implementation", errors)
    _require_string(implementation.get("language"), f"{location}: implementation.language", errors)
    for field in ("source_artifacts", "compiled_artifacts", "disassembly_artifacts"):
        values = _validate_hashed_artifacts(
            implementation.get(field), f"{location}: implementation.{field}", root, errors, strict
        )
        if (
            strict
            and field in {"source_artifacts", "compiled_artifacts"}
            and maturity in AVAILABLE_PATTERN_MATURITIES
            and not _has_concrete_content(values)
        ):
            errors.append(f"{location}: {maturity} Capsule requires implementation.{field}")
    integration_version = _reference(implementation.get("integration_version_id"), "version", f"{location}: implementation.integration_version_id", indexes, errors)
    if maturity in {"runtime_validated", "certified_lowering"} and integration_version is None:
        errors.append(f"{location}: {maturity} Capsule requires implementation.integration_version_id")
    validation = _require_mapping(record.get("validation"), f"{location}: validation", errors)
    _reference_list(validation.get("experiment_ids"), "experiment", f"{location}: validation.experiment_ids", indexes, errors)
    if strict and maturity in {"differential_validated", "runtime_validated", "certified_lowering"} and not _has_concrete_content(validation.get("experiment_ids")):
        errors.append(f"{location}: {maturity} Capsule requires validation.experiment_ids")
    negative_cases = _require_list(
        validation.get("negative_cases"), f"{location}: validation.negative_cases", errors
    )
    if strict and maturity in AVAILABLE_PATTERN_MATURITIES and not _has_concrete_content(negative_cases):
        errors.append(f"{location}: {maturity} Capsule requires validation.negative_cases")
    launch = _require_mapping(record.get("launch_contract"), f"{location}: launch_contract", errors)
    for field in ("grid", "block", "cluster", "dynamic_shared_memory"):
        _require_string(launch.get(field), f"{location}: launch_contract.{field}", errors)
    streams = _require_list(
        launch.get("stream_semantics"), f"{location}: launch_contract.stream_semantics", errors
    )
    if strict and maturity in AVAILABLE_PATTERN_MATURITIES and not _has_concrete_content(streams):
        errors.append(f"{location}: {maturity} Capsule requires launch_contract.stream_semantics")


def _validate_task(record: dict[str, Any], location: str, indexes: dict[str, dict[str, Any]], root: Path, errors: list[str], strict: bool) -> None:
    handoff = _require_mapping(record.get("handoff"), f"{location}: handoff", errors)
    if handoff.get("requested_by_role") != "main_agent":
        errors.append(f"{location}: handoff.requested_by_role must be 'main_agent'")
    if handoff.get("assigned_role") != "lowering_agent":
        errors.append(f"{location}: handoff.assigned_role must be 'lowering_agent'")
    frontend = _require_mapping(record.get("frontend_contract"), f"{location}: frontend_contract", errors)
    if strict:
        for field in ("target_ir_id", "target_ir_digest"):
            _require_concrete(frontend.get(field), f"{location}: frontend_contract.{field}", errors)
    target_record = _reference(frontend.get("target_ir_id"), "runtime_ir", f"{location}: frontend_contract.target_ir_id", indexes, errors)
    if target_record is not None:
        ir = target_record.get("ir")
        state = ir.get("state") if isinstance(ir, dict) else None
        if not _is_placeholder(state) and state != "target":
            errors.append(f"{location}: frontend_contract.target_ir_id must reference target IR, got state {state!r}")
    _require_string(frontend.get("target_ir_digest"), f"{location}: frontend_contract.target_ir_digest", errors)
    operation_ids = _require_list(frontend.get("operation_ids"), f"{location}: frontend_contract.operation_ids", errors)
    concrete_operation_ids = [value for value in operation_ids if _concrete(value)]
    if len(concrete_operation_ids) != len(set(concrete_operation_ids)):
        errors.append(f"{location}: frontend_contract.operation_ids contains duplicates")
    if target_record is not None:
        graph_facts = _target_ir_graph_facts(target_record, root, location, errors)
        if graph_facts is not None:
            actual_digest, known_operation_ids = graph_facts
            declared_digest = frontend.get("target_ir_digest")
            if _concrete(declared_digest) and declared_digest != actual_digest:
                errors.append(
                    f"{location}: frontend_contract.target_ir_digest {declared_digest!r} "
                    f"does not match graph digest {actual_digest!r}"
                )
            unknown_operations = sorted(set(concrete_operation_ids) - known_operation_ids)
            if unknown_operations:
                errors.append(
                    f"{location}: frontend_contract.operation_ids are absent from target IR: "
                    f"{unknown_operations}"
                )
    _require_list(frontend.get("external_dependency_ids"), f"{location}: frontend_contract.external_dependency_ids", errors)
    recipe = _versioned_reference(frontend.get("recipe"), "recipe_id", "recipe_version", "recipe", f"{location}: frontend_contract.recipe", indexes, errors)
    if strict:
        recipe_ref = frontend.get("recipe", {})
        for field in ("recipe_id", "recipe_version"):
            value = recipe_ref.get(field) if isinstance(recipe_ref, dict) else None
            _require_concrete(value, f"{location}: frontend_contract.recipe.{field}", errors)
    obligations = _require_list(frontend.get("backend_obligation_ids"), f"{location}: frontend_contract.backend_obligation_ids", errors)
    if recipe is not None:
        recipe_obligations = recipe.get("backend_obligations", [])
        if not isinstance(recipe_obligations, list):
            errors.append(f"{location}: referenced Recipe backend_obligations must be a list")
            recipe_obligations = []
        known = {
            item.get("obligation_id")
            for item in recipe_obligations
            if isinstance(item, dict)
        }
        for index, obligation_id in enumerate(obligations):
            if _concrete(obligation_id) and obligation_id not in known:
                errors.append(f"{location}: frontend_contract.backend_obligation_ids[{index}] references unknown Recipe obligation {obligation_id!r}")
    backend = _require_mapping(record.get("backend_contract"), f"{location}: backend_contract", errors)
    if strict:
        for field in ("target_profile_id", "framework_contract_id"):
            _require_concrete(backend.get(field), f"{location}: backend_contract.{field}", errors)
    _reference(backend.get("target_profile_id"), "backend_target_profile", f"{location}: backend_contract.target_profile_id", indexes, errors)
    framework = _reference(backend.get("framework_contract_id"), "backend_framework_contract", f"{location}: backend_contract.framework_contract_id", indexes, errors)
    runtime_modes = _require_list(backend.get("runtime_modes"), f"{location}: backend_contract.runtime_modes", errors)
    if strict and not _has_concrete_content(runtime_modes):
        errors.append(f"{location}: complete Task requires backend_contract.runtime_modes")
    if framework is not None:
        framework_modes = _list_or_empty(framework.get("mode_matrix", []))
        supported_modes = {
            item.get("mode"): item.get("support")
            for item in framework_modes
            if isinstance(item, dict) and _concrete(item.get("mode"))
        }
        for index, mode in enumerate(runtime_modes):
            if _concrete(mode) and supported_modes.get(mode) != "supported":
                errors.append(
                    f"{location}: backend_contract.runtime_modes[{index}] {mode!r} "
                    "is not supported by the Framework Contract"
                )
    semantic = _require_mapping(record.get("semantic_boundary"), f"{location}: semantic_boundary", errors)
    for field in ("inputs", "outputs", "dependency_tokens", "buffer_and_memory_effects", "placement_and_progress_constraints"):
        values = _require_list(semantic.get(field), f"{location}: semantic_boundary.{field}", errors)
        if strict and not _has_concrete_content(values):
            errors.append(f"{location}: complete Task requires semantic_boundary.{field}")
    delegation = _require_mapping(record.get("delegation"), f"{location}: delegation", errors)
    allowed = _require_list(delegation.get("allowed_freedom"), f"{location}: delegation.allowed_freedom", errors)
    forbidden = _require_list(delegation.get("forbidden_changes"), f"{location}: delegation.forbidden_changes", errors)
    if strict and not _has_concrete_content(operation_ids):
        errors.append(f"{location}: complete Task requires frontend_contract.operation_ids")
    if strict and not _has_concrete_content(obligations):
        errors.append(f"{location}: complete Task requires frontend_contract.backend_obligation_ids")
    if strict and not _has_concrete_content(allowed):
        errors.append(f"{location}: complete Task requires delegation.allowed_freedom")
    if not _has_concrete_content(forbidden):
        errors.append(f"{location}: delegation.forbidden_changes must be non-empty")
    required = _require_mapping(record.get("required_validation"), f"{location}: required_validation", errors)
    for field in ("static", "differential", "runtime", "endpoint", "independent_review"):
        values = _require_list(required.get(field), f"{location}: required_validation.{field}", errors)
        if strict and not _has_concrete_content(values):
            errors.append(f"{location}: complete Task requires required_validation.{field}")
    deliverables = _require_list(
        record.get("required_deliverables"), f"{location}: required_deliverables", errors
    )
    required_deliverables = {
        "lowering_plan",
        "lowering_result",
        "realized_ir_and_source_map_when_lowered",
        "explicit_blocker_or_change_request_when_not_lowered",
    }
    concrete_deliverables = {value for value in deliverables if _concrete(value)}
    missing_deliverables = sorted(required_deliverables - concrete_deliverables)
    if missing_deliverables:
        errors.append(f"{location}: required_deliverables is missing {missing_deliverables}")


def _task_frozen_values(task: dict[str, Any]) -> dict[str, Any]:
    frontend = task.get("frontend_contract", {})
    backend = task.get("backend_contract", {})
    return {
        "target_ir_id": frontend.get("target_ir_id") if isinstance(frontend, dict) else None,
        "target_ir_digest": frontend.get("target_ir_digest") if isinstance(frontend, dict) else None,
        "target_profile_id": backend.get("target_profile_id") if isinstance(backend, dict) else None,
        "framework_contract_id": backend.get("framework_contract_id") if isinstance(backend, dict) else None,
    }


def _compare_frozen(actual: dict[str, Any], expected: dict[str, Any], location: str, errors: list[str]) -> None:
    for field, expected_value in expected.items():
        actual_value = actual.get(field)
        _require_string(actual_value, f"{location}.{field}", errors)
        if _concrete(actual_value) and _concrete(expected_value) and actual_value != expected_value:
            errors.append(f"{location}.{field} {actual_value!r} differs from Task value {expected_value!r}")


def _validate_plan(record: dict[str, Any], location: str, indexes: dict[str, dict[str, Any]], errors: list[str], strict: bool) -> None:
    if strict:
        _require_concrete(record.get("task_id"), f"{location}: task_id", errors)
    task = _reference(record.get("task_id"), "backend_lowering_task", f"{location}: task_id", indexes, errors)
    parent_id = record.get("parent_plan_id")
    if parent_id is not None:
        parent = _reference(parent_id, "backend_lowering_plan", f"{location}: parent_plan_id", indexes, errors)
        if parent is not None and task is not None and parent.get("task_id") != task.get("task_id"):
            errors.append(f"{location}: parent Plan belongs to a different Task")
    frozen = _require_mapping(record.get("frozen_input"), f"{location}: frozen_input", errors)
    if strict:
        for field in ("target_ir_id", "target_ir_digest", "target_profile_id", "framework_contract_id"):
            _require_concrete(frozen.get(field), f"{location}: frozen_input.{field}", errors)
    if task is not None:
        _compare_frozen(frozen, _task_frozen_values(task), f"{location}: frozen_input", errors)
    partitions = _require_list(record.get("partitions"), f"{location}: partitions", errors)
    assigned: list[str] = []
    partition_ids: set[str] = set()
    for index, value in enumerate(partitions):
        item_location = f"{location}: partitions[{index}]"
        partition = _require_mapping(value, item_location, errors)
        partition_id = partition.get("partition_id")
        _require_string(partition_id, f"{item_location}.partition_id", errors)
        if _concrete(partition_id):
            if partition_id in partition_ids:
                errors.append(f"{location}: duplicate partition_id {partition_id!r}")
            partition_ids.add(partition_id)
        operation_ids = _require_list(partition.get("operation_ids"), f"{item_location}.operation_ids", errors)
        if strict and not _has_concrete_content(operation_ids):
            errors.append(f"{item_location}.operation_ids must be non-empty")
        assigned.extend(value for value in operation_ids if isinstance(value, str) and not _is_placeholder(value))
        _require_string(
            partition.get("implementation_kind"), f"{item_location}.implementation_kind", errors
        )
        _require_list(partition.get("boundary_effects"), f"{item_location}.boundary_effects", errors)
        provider = _require_mapping(partition.get("provider"), f"{item_location}.provider", errors)
        status = provider.get("status")
        kind = provider.get("kind")
        if not _is_placeholder(status) and status not in {"available", "missing"}:
            errors.append(f"{item_location}.provider.status must be 'available' or 'missing'")
        if status == "missing":
            if kind != "missing":
                errors.append(f"{item_location}.provider.kind must be 'missing' when status is missing")
            if strict:
                _require_concrete(provider.get("missing_capability"), f"{item_location}.provider.missing_capability", errors)
        elif status == "available":
            if kind == "pattern":
                pattern = _versioned_reference(provider, "pattern_id", "pattern_version", "backend_lowering_pattern", f"{item_location}.provider", indexes, errors)
                if pattern is not None:
                    identity = pattern.get("identity", {})
                    if (
                        not isinstance(identity, dict)
                        or identity.get("implementation_status") != "executable"
                        or identity.get("maturity") not in AVAILABLE_PATTERN_MATURITIES
                    ):
                        errors.append(
                            f"{item_location}.provider references a Pattern that is not compiled and executable"
                        )
            elif kind == "capsule":
                capsule = _versioned_reference(provider, "capsule_id", "capsule_version", "backend_kernel_capsule", f"{item_location}.provider", indexes, errors)
                if capsule is not None:
                    identity = capsule.get("identity", {})
                    maturity = identity.get("maturity") if isinstance(identity, dict) else None
                    if maturity in {"draft", "deprecated"} or _is_placeholder(maturity):
                        errors.append(f"{item_location}.provider references a Capsule that is not compiled and available")
                    if task is not None:
                        expected_target = _task_frozen_values(task).get("target_profile_id")
                        capsule_target = identity.get("target_profile_id") if isinstance(identity, dict) else None
                        if _concrete(expected_target) and capsule_target != expected_target:
                            errors.append(f"{item_location}.provider Capsule targets a different Target Profile")
            elif kind == "external":
                symbol = provider.get("external_symbol")
                _require_concrete(symbol, f"{item_location}.provider.external_symbol", errors)
                framework: Optional[dict[str, Any]] = None
                if task is not None:
                    framework_id = _task_frozen_values(task).get("framework_contract_id")
                    framework = indexes["backend_framework_contract"].get(framework_id)
                raw_symbols = framework.get("external_symbols", []) if isinstance(framework, dict) else []
                declared_symbols = {
                    value for value in _list_or_empty(raw_symbols) if _concrete(value)
                }
                if _concrete(symbol) and symbol not in declared_symbols:
                    errors.append(
                        f"{item_location}.provider.external_symbol {symbol!r} is not declared "
                        "by the Task Framework Contract"
                    )
            else:
                errors.append(f"{item_location}.provider.kind must be pattern, capsule, or external when available")
    if strict and not partitions:
        errors.append(f"{location}: complete Plan requires partitions")
    if task is not None:
        frontend = task.get("frontend_contract", {})
        expected_operations = _list_or_empty(
            frontend.get("operation_ids", []) if isinstance(frontend, dict) else []
        )
        expected = [value for value in expected_operations if isinstance(value, str) and not _is_placeholder(value)]
        unknown = sorted(set(assigned) - set(expected))
        missing = sorted(set(expected) - set(assigned))
        duplicates = sorted({value for value in assigned if assigned.count(value) > 1})
        if unknown:
            errors.append(f"{location}: partitions contain operations outside Task: {unknown}")
        if strict and missing:
            errors.append(f"{location}: partitions do not cover Task operations: {missing}")
        if duplicates:
            errors.append(f"{location}: operations assigned to multiple primary partitions: {duplicates}")
    runtime_plan = _require_mapping(record.get("runtime_plan"), f"{location}: runtime_plan", errors)
    _require_string(runtime_plan.get("adapter_abi"), f"{location}: runtime_plan.adapter_abi", errors)
    for field in ("resource_lifecycle", "stream_and_event_schedule", "graph_capture_constraints"):
        values = _require_list(runtime_plan.get(field), f"{location}: runtime_plan.{field}", errors)
        if strict and not _has_concrete_content(values):
            errors.append(f"{location}: complete Plan requires runtime_plan.{field}")


def _validate_result(record: dict[str, Any], location: str, indexes: dict[str, dict[str, Any]], root: Path, errors: list[str], strict: bool) -> None:
    status = record.get("status")
    _require_string(status, f"{location}: status", errors)
    if not _is_placeholder(status) and status not in RESULT_STATUSES:
        errors.append(f"{location}: status must be one of {sorted(RESULT_STATUSES)}")
    if strict:
        _require_concrete(record.get("task_id"), f"{location}: task_id", errors)
        _require_concrete(record.get("plan_id"), f"{location}: plan_id", errors)
    task = _reference(record.get("task_id"), "backend_lowering_task", f"{location}: task_id", indexes, errors)
    plan = _reference(record.get("plan_id"), "backend_lowering_plan", f"{location}: plan_id", indexes, errors)
    if task is not None and plan is not None and plan.get("task_id") != task.get("task_id"):
        errors.append(f"{location}: Plan belongs to a different Task")
    frozen = _require_mapping(record.get("frozen_input"), f"{location}: frozen_input", errors)
    if strict:
        for field in ("target_ir_id", "target_ir_digest"):
            _require_concrete(frozen.get(field), f"{location}: frozen_input.{field}", errors)
    if task is not None:
        expected = _task_frozen_values(task)
        _compare_frozen(frozen, {key: expected[key] for key in ("target_ir_id", "target_ir_digest")}, f"{location}: frozen_input", errors)
    delivery = _require_mapping(record.get("delivery"), f"{location}: delivery", errors)
    if "realized_backend_obligation_ids" in delivery:
        errors.append(
            f"{location}: delivery.realized_backend_obligation_ids belongs to the Version manifest"
        )
    version = _reference(delivery.get("version_id"), "version", f"{location}: delivery.version_id", indexes, errors)
    realized_ir = _reference(delivery.get("realized_ir_id"), "runtime_ir", f"{location}: delivery.realized_ir_id", indexes, errors)
    delivered_capsules = _capsule_reference_list(delivery.get("capsule_references"), f"{location}: delivery.capsule_references", indexes, errors)
    checks = _require_mapping(record.get("contract_checks"), f"{location}: contract_checks", errors)
    evidence = _require_mapping(record.get("evidence"), f"{location}: evidence", errors)
    experiment_ids = _require_list(
        evidence.get("experiment_ids"), f"{location}: evidence.experiment_ids", errors
    )
    experiments = _experiment_reference_list(
        experiment_ids, f"{location}: evidence.experiment_ids", indexes, errors
    )
    review_artifacts = _validate_hashed_artifacts(
        evidence.get("independent_review_artifacts"),
        f"{location}: evidence.independent_review_artifacts",
        root,
        errors,
        strict=status == "lowered" and strict,
    )
    blockers = _require_list(record.get("blockers"), f"{location}: blockers", errors)
    changes = _require_list(record.get("target_ir_change_requests"), f"{location}: target_ir_change_requests", errors)
    ambiguities = _require_list(record.get("contract_ambiguities"), f"{location}: contract_ambiguities", errors)
    if status == "lowered":
        if plan is not None:
            plan_partitions = _list_or_empty(plan.get("partitions", []))
            missing_partitions = [
                item.get("partition_id")
                for item in plan_partitions
                if isinstance(item, dict)
                and isinstance(item.get("provider"), dict)
                and item["provider"].get("status") != "available"
            ]
            if missing_partitions:
                errors.append(f"{location}: lowered Result references Plan with unavailable partitions: {missing_partitions}")
        if not _concrete(delivery.get("version_id")) or version is None:
            errors.append(f"{location}: lowered Result requires delivery.version_id")
        if not _concrete(delivery.get("realized_ir_id")) or realized_ir is None:
            errors.append(f"{location}: lowered Result requires delivery.realized_ir_id")
        if realized_ir is not None:
            ir = realized_ir.get("ir", {})
            ir_state = ir.get("state") if isinstance(ir, dict) else None
            if ir_state not in {"realized", "validated"}:
                errors.append(f"{location}: lowered Result requires realized or validated IR, got {ir_state!r}")
        for field in ("target_to_realized_ir", "source_map", "unsupported_modes_fail_closed"):
            if checks.get(field) != "passed":
                errors.append(f"{location}: lowered Result requires contract_checks.{field} = 'passed'")
        if _has_concrete_content(blockers) or _has_concrete_content(changes) or _has_concrete_content(ambiguities):
            errors.append(f"{location}: lowered Result cannot retain blockers, target change requests, or ambiguities")
        if version is not None and task is not None and realized_ir is not None:
            compiler = version.get("compiler_realization", {})
            task_frontend = task.get("frontend_contract", {})
            expected_target = (
                task_frontend.get("target_ir_id") if isinstance(task_frontend, dict) else None
            )
            if not isinstance(compiler, dict) or compiler.get("target_ir_id") != expected_target or compiler.get("realized_ir_id") != delivery.get("realized_ir_id"):
                errors.append(f"{location}: delivery Version must link the Task target IR to the delivered realized IR")
            raw_version_obligations = (
                compiler.get("realized_backend_obligation_ids", [])
                if isinstance(compiler, dict)
                else []
            )
            if not isinstance(raw_version_obligations, list):
                errors.append(
                    f"{location}: delivery Version realized_backend_obligation_ids must be a list"
                )
            version_obligations = {
                value for value in _list_or_empty(raw_version_obligations) if _concrete(value)
            }
            raw_declared_obligations = (
                task_frontend.get("backend_obligation_ids", [])
                if isinstance(task_frontend, dict)
                else []
            )
            declared_obligations = {
                value for value in _list_or_empty(raw_declared_obligations) if _concrete(value)
            }
            if version_obligations != declared_obligations:
                errors.append(
                    f"{location}: delivery Version does not realize exactly the Task obligations"
                )
            provenance = realized_ir.get("provenance", {})
            source_version_id = provenance.get("source_version_id") if isinstance(provenance, dict) else None
            if source_version_id != delivery.get("version_id"):
                errors.append(
                    f"{location}: delivered realized IR must link back to delivery.version_id"
                )
        if task is not None:
            expected_target = _task_frozen_values(task).get("target_profile_id")
            for capsule in delivered_capsules:
                identity = capsule.get("identity", {})
                capsule_target = identity.get("target_profile_id") if isinstance(identity, dict) else None
                if _concrete(expected_target) and capsule_target != expected_target:
                    errors.append(f"{location}: delivered Capsule targets a different Target Profile")
        version_runtime = version.get("runtime_contract", {}) if version is not None else {}
        _require_experiments_measure_version(
            experiments,
            delivery.get("version_id"),
            f"{location}: evidence.experiment_ids",
            errors,
            expected_baseline_config=(
                version_runtime.get("baseline_config")
                if isinstance(version_runtime, dict)
                else None
            ),
            expected_workload_fingerprint=(
                version_runtime.get("workload_fingerprint")
                if isinstance(version_runtime, dict)
                else None
            ),
        )
        if strict and not _has_concrete_content(experiment_ids):
            errors.append(f"{location}: lowered Result requires Experiment evidence")
        if strict and not _has_concrete_content(review_artifacts):
            errors.append(f"{location}: lowered Result requires independent review artifacts")
    elif status == "lowering_blocked" and strict and not _has_concrete_content(blockers):
        errors.append(f"{location}: lowering_blocked Result requires blockers")
    elif status == "target_ir_change_requested" and strict and not _has_concrete_content(changes):
        errors.append(f"{location}: target_ir_change_requested Result requires target_ir_change_requests")
    elif status == "contract_ambiguous" and strict and not _has_concrete_content(ambiguities):
        errors.append(f"{location}: contract_ambiguous Result requires contract_ambiguities")
    payloads = {
        "lowering_blocked": blockers,
        "target_ir_change_requested": changes,
        "contract_ambiguous": ambiguities,
    }
    if status in payloads:
        conflicting = [
            name for name, values in payloads.items()
            if name != status and _has_concrete_content(values)
        ]
        if conflicting:
            errors.append(f"{location}: {status} Result contains payloads for {conflicting}")
    if status in RESULT_STATUSES - {"lowered"}:
        if _concrete(delivery.get("realized_ir_id")):
            errors.append(f"{location}: non-lowered Result cannot deliver realized_ir_id")


def _validate_session(record: dict[str, Any], location: str, indexes: dict[str, dict[str, Any]], root: Path, errors: list[str], strict: bool) -> None:
    frozen = _require_mapping(record.get("frozen_contract"), f"{location}: frozen_contract", errors)
    if strict:
        for field in ("task_id", "initial_plan_id", "target_ir_id", "target_ir_digest", "target_profile_id", "framework_contract_id"):
            _require_concrete(frozen.get(field), f"{location}: frozen_contract.{field}", errors)
    task = _reference(frozen.get("task_id"), "backend_lowering_task", f"{location}: frozen_contract.task_id", indexes, errors)
    plan = _reference(frozen.get("initial_plan_id"), "backend_lowering_plan", f"{location}: frozen_contract.initial_plan_id", indexes, errors)
    if task is not None:
        _compare_frozen(frozen, _task_frozen_values(task), f"{location}: frozen_contract", errors)
    if task is not None and plan is not None and plan.get("task_id") != task.get("task_id"):
        errors.append(f"{location}: initial Plan belongs to a different Task")
    search = _require_mapping(record.get("search_space"), f"{location}: search_space", errors)
    if search.get("semantic_changes") != "forbidden":
        errors.append(f"{location}: search_space.semantic_changes must be 'forbidden'")
    parameters = _require_list(search.get("tunable_parameters"), f"{location}: search_space.tunable_parameters", errors)
    names: set[str] = set()
    for index, value in enumerate(parameters):
        parameter = _require_mapping(value, f"{location}: search_space.tunable_parameters[{index}]", errors)
        name = parameter.get("name")
        _require_string(name, f"{location}: search_space.tunable_parameters[{index}].name", errors)
        if _concrete(name):
            if name in names:
                errors.append(f"{location}: duplicate tunable parameter {name!r}")
            names.add(name)
        for field in ("domain", "rationale"):
            _require_string(parameter.get(field), f"{location}: search_space.tunable_parameters[{index}].{field}", errors)
    if strict and not names:
        errors.append(f"{location}: complete Tuning Session requires tunable_parameters")
    _require_list(search.get("fixed_decisions"), f"{location}: search_space.fixed_decisions", errors)
    _require_list(search.get("forbidden_changes"), f"{location}: search_space.forbidden_changes", errors)
    validation = _require_mapping(record.get("validation_contract"), f"{location}: validation_contract", errors)
    baseline_path = validation.get("baseline_config")
    if baseline_path != "baseline/baseline-config.yaml":
        errors.append(f"{location}: validation_contract.baseline_config must be 'baseline/baseline-config.yaml'")
    elif not (root / baseline_path).is_file():
        errors.append(f"{location}: validation baseline does not exist")
    _require_string(
        validation.get("workload_fingerprint"),
        f"{location}: validation_contract.workload_fingerprint",
        errors,
    )
    if strict:
        _require_concrete(
            validation.get("workload_fingerprint"),
            f"{location}: validation_contract.workload_fingerprint",
            errors,
        )
    checks = _require_list(validation.get("required_checks_before_measurement"), f"{location}: validation_contract.required_checks_before_measurement", errors)
    if strict and not _has_concrete_content(checks):
        errors.append(f"{location}: complete Tuning Session requires checks before measurement")
    stopping = _require_mapping(record.get("stopping_policy"), f"{location}: stopping_policy", errors)
    for field in ("accepted_conditions", "stop_conditions"):
        values = _require_list(stopping.get(field), f"{location}: stopping_policy.{field}", errors)
        if strict and not _has_concrete_content(values):
            errors.append(f"{location}: complete Tuning Session requires stopping_policy.{field}")
    lifecycle = _require_mapping(record.get("lifecycle"), f"{location}: lifecycle", errors)
    lifecycle_status = lifecycle.get("status")
    if lifecycle_status not in {"open", "closed"}:
        errors.append(f"{location}: lifecycle.status must be 'open' or 'closed'")
    selected_attempt_id = lifecycle.get("selected_attempt_id")
    closure_reason = lifecycle.get("closure_reason")
    if lifecycle_status == "open":
        if _concrete(selected_attempt_id) or _concrete(closure_reason):
            errors.append(f"{location}: open Session cannot have a selected Attempt or closure reason")
    elif lifecycle_status == "closed":
        _require_concrete(closure_reason, f"{location}: lifecycle.closure_reason", errors)
        if _concrete(selected_attempt_id):
            selected = _reference(
                selected_attempt_id,
                "backend_tuning_attempt",
                f"{location}: lifecycle.selected_attempt_id",
                indexes,
                errors,
            )
            if selected is not None:
                if selected.get("session_id") != record.get("session_id"):
                    errors.append(f"{location}: selected Attempt belongs to a different Session")
                evaluation = selected.get("evaluation", {})
                disposition = evaluation.get("disposition") if isinstance(evaluation, dict) else None
                if disposition in {None, "pending"} or _is_placeholder(disposition):
                    errors.append(f"{location}: selected Attempt must have a non-pending disposition")


def _validate_attempt(record: dict[str, Any], location: str, indexes: dict[str, dict[str, Any]], errors: list[str], strict: bool) -> None:
    if strict:
        _require_concrete(record.get("session_id"), f"{location}: session_id", errors)
    session = _reference(record.get("session_id"), "backend_tuning_session", f"{location}: session_id", indexes, errors)
    parents = _require_list(record.get("parent_attempt_ids"), f"{location}: parent_attempt_ids", errors)
    for index, parent_id in enumerate(parents):
        parent = _reference(parent_id, "backend_tuning_attempt", f"{location}: parent_attempt_ids[{index}]", indexes, errors)
        if parent is not None and parent.get("session_id") != record.get("session_id"):
            errors.append(f"{location}: parent Attempt {parent_id!r} belongs to a different Session")
    change = _require_mapping(record.get("change"), f"{location}: change", errors)
    _require_string(change.get("hypothesis"), f"{location}: change.hypothesis", errors)
    dimensions = _require_list(change.get("changed_dimensions"), f"{location}: change.changed_dimensions", errors)
    parameters = _require_mapping(change.get("parameters"), f"{location}: change.parameters", errors)
    concrete_dimensions = [value for value in dimensions if _concrete(value)]
    if len(concrete_dimensions) != len(set(concrete_dimensions)):
        errors.append(f"{location}: change.changed_dimensions contains duplicates")
    if strict and not _has_concrete_content(dimensions):
        errors.append(f"{location}: complete Tuning Attempt requires change.changed_dimensions")
    if session is not None:
        search = session.get("search_space", {})
        tunable_parameters = _list_or_empty(
            search.get("tunable_parameters", []) if isinstance(search, dict) else []
        )
        tunable = {
            item.get("name")
            for item in tunable_parameters
            if isinstance(item, dict)
        }
        for dimension in dimensions:
            if _concrete(dimension) and dimension not in tunable:
                errors.append(f"{location}: changed dimension {dimension!r} is outside the Session search space")
            if _concrete(dimension) and dimension not in parameters:
                errors.append(f"{location}: changed dimension {dimension!r} has no value in change.parameters")
        non_string_parameters = [key for key in parameters if not isinstance(key, str)]
        if non_string_parameters:
            errors.append(f"{location}: change.parameters keys must be strings")
        undeclared_parameters = sorted(
            key for key in parameters
            if isinstance(key, str) and key not in set(concrete_dimensions)
        )
        if undeclared_parameters:
            errors.append(
                f"{location}: change.parameters contains undeclared dimensions {undeclared_parameters}"
            )
    implementation = _require_mapping(record.get("implementation"), f"{location}: implementation", errors)
    if strict:
        _require_concrete(implementation.get("plan_id"), f"{location}: implementation.plan_id", errors)
    plan = _reference(implementation.get("plan_id"), "backend_lowering_plan", f"{location}: implementation.plan_id", indexes, errors)
    capsules = _capsule_reference_list(implementation.get("capsule_references"), f"{location}: implementation.capsule_references", indexes, errors)
    version = _reference(implementation.get("version_id"), "version", f"{location}: implementation.version_id", indexes, errors)
    if session is not None and plan is not None:
        frozen = session.get("frozen_contract", {})
        if isinstance(frozen, dict) and plan.get("task_id") != frozen.get("task_id"):
            errors.append(f"{location}: implementation Plan belongs to a different Task than the Session")
        plan_frozen = plan.get("frozen_input", {})
        for field in ("target_ir_id", "target_ir_digest"):
            if isinstance(frozen, dict) and isinstance(plan_frozen, dict) and _concrete(frozen.get(field)) and plan_frozen.get(field) != frozen.get(field):
                errors.append(f"{location}: implementation Plan changes frozen {field}")
        expected_target = frozen.get("target_profile_id") if isinstance(frozen, dict) else None
        for capsule in capsules:
            identity = capsule.get("identity", {})
            capsule_target = identity.get("target_profile_id") if isinstance(identity, dict) else None
            if _concrete(expected_target) and capsule_target != expected_target:
                errors.append(f"{location}: implementation Capsule targets a different Target Profile")
    evidence = _require_mapping(record.get("evidence"), f"{location}: evidence", errors)
    experiment_ids = _require_list(evidence.get("experiment_ids"), f"{location}: evidence.experiment_ids", errors)
    experiments = _experiment_reference_list(
        experiment_ids, f"{location}: evidence.experiment_ids", indexes, errors
    )
    session_validation = session.get("validation_contract", {}) if session is not None else {}
    version_runtime = version.get("runtime_contract", {}) if version is not None else {}
    session_baseline = (
        session_validation.get("baseline_config")
        if isinstance(session_validation, dict)
        else None
    )
    session_workload = (
        session_validation.get("workload_fingerprint")
        if isinstance(session_validation, dict)
        else None
    )
    version_baseline = (
        version_runtime.get("baseline_config") if isinstance(version_runtime, dict) else None
    )
    version_workload = (
        version_runtime.get("workload_fingerprint")
        if isinstance(version_runtime, dict)
        else None
    )
    for field, session_value, version_value in (
        ("baseline_config", session_baseline, version_baseline),
        ("workload_fingerprint", session_workload, version_workload),
    ):
        if _concrete(session_value) and _concrete(version_value) and session_value != version_value:
            errors.append(
                f"{location}: implementation Version {field} differs from the frozen Session"
            )
    _require_experiments_measure_version(
        experiments,
        implementation.get("version_id"),
        f"{location}: evidence.experiment_ids",
        errors,
        expected_baseline_config=(
            session_baseline if _concrete(session_baseline) else version_baseline
        ),
        expected_workload_fingerprint=(
            session_workload if _concrete(session_workload) else version_workload
        ),
    )
    evaluation = _require_mapping(record.get("evaluation"), f"{location}: evaluation", errors)
    stage = evaluation.get("stage")
    disposition = evaluation.get("disposition")
    failure_class = evaluation.get("failure_class")
    next_action = evaluation.get("next_action")
    if not _is_placeholder(stage) and stage not in ATTEMPT_STAGES:
        errors.append(f"{location}: evaluation.stage must be one of {sorted(ATTEMPT_STAGES)}")
    if not _is_placeholder(disposition) and disposition not in ATTEMPT_DISPOSITIONS:
        errors.append(f"{location}: evaluation.disposition must be one of {sorted(ATTEMPT_DISPOSITIONS)}")
    if not _is_placeholder(failure_class) and failure_class not in ATTEMPT_FAILURE_CLASSES:
        errors.append(f"{location}: evaluation.failure_class must be one of {sorted(ATTEMPT_FAILURE_CLASSES)}")
    if not _is_placeholder(next_action) and next_action not in ATTEMPT_NEXT_ACTIONS:
        errors.append(f"{location}: evaluation.next_action must be one of {sorted(ATTEMPT_NEXT_ACTIONS)}")
    if stage == "proposed" and disposition != "pending":
        errors.append(f"{location}: proposed Attempt must have pending disposition")
    if stage != "proposed" and not _is_placeholder(stage):
        if plan is not None:
            plan_partitions = _list_or_empty(plan.get("partitions", []))
            unavailable = [
                item.get("partition_id")
                for item in plan_partitions
                if isinstance(item, dict)
                and isinstance(item.get("provider"), dict)
                and item["provider"].get("status") != "available"
            ]
            if unavailable:
                errors.append(f"{location}: completed Attempt uses Plan with unavailable partitions: {unavailable}")
        if not capsules and version is None:
            errors.append(f"{location}: completed Attempt requires a Capsule or Version identity")
    if stage in {"runtime_validated", "measured"} and version is None:
        errors.append(f"{location}: {stage} Attempt requires implementation.version_id")
    if stage != "proposed" and not _is_placeholder(stage) and strict and not _has_concrete_content(experiment_ids):
        errors.append(f"{location}: completed Attempt stage requires Experiment evidence")
    if disposition != "pending" and not _is_placeholder(disposition) and strict and not _has_concrete_content(experiment_ids):
        errors.append(f"{location}: non-pending disposition requires Experiment evidence")
    escalation = _require_mapping(record.get("escalation"), f"{location}: escalation", errors)
    requested_changes = _require_list(escalation.get("requested_target_ir_changes"), f"{location}: escalation.requested_target_ir_changes", errors)
    ambiguities = _require_list(escalation.get("contract_ambiguities"), f"{location}: escalation.contract_ambiguities", errors)
    if next_action == "request_target_ir_change" and not _has_concrete_content(requested_changes):
        errors.append(f"{location}: request_target_ir_change requires escalation.requested_target_ir_changes")
    if next_action != "request_target_ir_change" and _has_concrete_content(requested_changes):
        errors.append(f"{location}: requested target IR changes require next_action request_target_ir_change")
    if disposition == "pending" and (_has_concrete_content(requested_changes) or _has_concrete_content(ambiguities)):
        errors.append(f"{location}: pending Attempt cannot contain a resolved escalation")


def _detect_attempt_cycles(indexes: dict[str, dict[str, Any]], errors: list[str]) -> None:
    attempts = indexes["backend_tuning_attempt"]
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(attempt_id: str, chain: list[str]) -> None:
        if attempt_id in visiting:
            start = chain.index(attempt_id) if attempt_id in chain else 0
            errors.append(f"backend tuning attempt cycle: {' -> '.join(chain[start:] + [attempt_id])}")
            return
        if attempt_id in visited:
            return
        record = attempts.get(attempt_id)
        if record is None:
            return
        visiting.add(attempt_id)
        parents = record.get("parent_attempt_ids", [])
        if not isinstance(parents, list):
            parents = []
        for parent_id in parents:
            if isinstance(parent_id, str) and parent_id in attempts:
                visit(parent_id, chain + [attempt_id])
        visiting.remove(attempt_id)
        visited.add(attempt_id)

    for attempt_id in sorted(attempts):
        visit(attempt_id, [])


def _detect_plan_cycles(indexes: dict[str, dict[str, Any]], errors: list[str]) -> None:
    plans = indexes["backend_lowering_plan"]
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(plan_id: str, chain: list[str]) -> None:
        if plan_id in visiting:
            start = chain.index(plan_id) if plan_id in chain else 0
            errors.append(f"backend lowering plan cycle: {' -> '.join(chain[start:] + [plan_id])}")
            return
        if plan_id in visited:
            return
        record = plans.get(plan_id)
        if record is None:
            return
        visiting.add(plan_id)
        parent_id = record.get("parent_plan_id")
        if isinstance(parent_id, str) and parent_id in plans:
            visit(parent_id, chain + [plan_id])
        visiting.remove(plan_id)
        visited.add(plan_id)

    for plan_id in sorted(plans):
        visit(plan_id, [])


def validate_backend_workspace(root: Path, strict: bool = False) -> list[str]:
    root = root.expanduser().resolve()
    errors: list[str] = []
    indexes: dict[str, dict[str, Any]] = {kind: {} for kind in RECORD_SPECS}
    external = _load_external_records(root)
    indexes.update(external)
    loaded: list[tuple[str, Path, dict[str, Any]]] = []
    loaded_paths: set[Path] = set()
    project_ids: dict[str, str] = {}

    for kind, spec in RECORD_SPECS.items():
        for path in sorted(root.glob(spec["pattern"])):
            record = _load_document(path, root, kind, errors)
            if record is None:
                continue
            location = path.relative_to(root).as_posix()
            _check_path_identity(kind, path, record, root, errors)
            id_field = spec["id_field"]
            record_id = record.get(id_field)
            version_field = spec.get("version_field")
            version = record.get(version_field) if version_field else None
            _require_string(record_id, f"{location}: {id_field}", errors)
            if version_field:
                _require_string(version, f"{location}: {version_field}", errors)
            key = f"{record_id}@{version}" if version_field else record_id
            if isinstance(key, str):
                if key in indexes[kind]:
                    errors.append(f"duplicate {kind} ID {key!r}")
                else:
                    indexes[kind][key] = record
            if isinstance(record.get("project_id"), str):
                project_ids[location] = record["project_id"]
            if strict:
                incomplete = _incomplete_paths(record)
                if incomplete:
                    errors.append(f"{location}: unresolved CHANGE_ME placeholders at {', '.join(incomplete)}")
            loaded.append((kind, path, record))
            loaded_paths.add(path.resolve())

    backend_root = root / "backend"
    if backend_root.is_dir():
        for path in sorted(backend_root.rglob("*.yaml")):
            if path.resolve() not in loaded_paths:
                errors.append(
                    f"{path.relative_to(root).as_posix()}: unrecognized backend record path"
                )

    baseline_path = root / "baseline/baseline-config.yaml"
    baseline_project_id: Optional[str] = None
    if baseline_path.is_file():
        try:
            baseline = load_yaml_subset(baseline_path)
            if isinstance(baseline, dict) and isinstance(baseline.get("project_id"), str):
                baseline_project_id = baseline["project_id"]
        except (OSError, YamlSubsetError):
            pass
    for location, project_id in project_ids.items():
        if baseline_project_id is not None and project_id != baseline_project_id:
            errors.append(f"{location}: project_id {project_id!r} differs from baseline {baseline_project_id!r}")

    for kind, path, record in loaded:
        location = path.relative_to(root).as_posix()
        if kind == "backend_target_profile":
            _validate_target(record, location, errors, strict)
        elif kind == "backend_framework_contract":
            _validate_framework(record, location, errors, strict)
        elif kind == "backend_lowering_pattern":
            _validate_pattern(record, location, errors, strict)
        elif kind == "backend_kernel_capsule":
            _validate_capsule(record, location, indexes, root, errors, strict)
        elif kind == "backend_lowering_task":
            _validate_task(record, location, indexes, root, errors, strict)
        elif kind == "backend_lowering_plan":
            _validate_plan(record, location, indexes, errors, strict)
        elif kind == "backend_lowering_result":
            _validate_result(record, location, indexes, root, errors, strict)
        elif kind == "backend_tuning_session":
            _validate_session(record, location, indexes, root, errors, strict)
        elif kind == "backend_tuning_attempt":
            _validate_attempt(record, location, indexes, errors, strict)

    _detect_plan_cycles(indexes, errors)
    _detect_attempt_cycles(indexes, errors)
    return errors


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    errors = validate_backend_workspace(args.workspace, strict=args.strict)
    result = {"valid": not errors, "errors": errors, "workspace": str(args.workspace)}
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    elif errors:
        print("INVALID")
        for error in errors:
            print(f"- {error}")
    else:
        print("VALID")
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
