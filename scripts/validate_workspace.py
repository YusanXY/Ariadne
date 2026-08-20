#!/usr/bin/env python3
"""Validate Ariadne record ownership and cross-record references."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any, Optional

from validate_search_graph import (
    YamlSubsetError,
    _safe_relative_path,
    load_yaml_subset,
    validate_graph,
)


RECORD_LOCATIONS = {
    "baseline_contract": "baseline/baseline-config.yaml",
    "search_graph": "search/search-graph.yaml",
}

FORBIDDEN_TOP_LEVEL_FIELDS = {
    "candidate": {"implementation", "observations", "performance", "correctness", "decision", "result", "profiles"},
    "version": {"hypothesis", "observations", "performance", "correctness", "decision", "result", "candidate_records"},
    "experiment": {"hypothesis", "implementation", "decision", "outcome"},
    "decision": {"hypothesis", "implementation", "observations", "performance", "correctness", "metrics", "profiles"},
    "runtime_ir": {"measurements", "metrics", "profiles", "decision", "outcome"},
    "ir_observation": {"raw_samples", "raw_artifacts", "profiles", "decision", "outcome"},
    "primitive_pass": {"observations", "performance", "speedup", "decision", "outcome"},
    "recipe": {"observations", "metrics", "performance", "evidence", "decision", "outcome"},
    "experience": {"measurements", "metrics", "profiles", "implementation", "decision"},
}

RECORD_PATTERNS = (
    ("candidate", "candidates/**/candidate.yaml"),
    ("version", "versions/**/version-manifest.yaml"),
    ("experiment", "experiments/**/experiment.yaml"),
    ("decision", "decisions/**/decision.yaml"),
    ("runtime_ir", "ir/**/manifest.yaml"),
    ("ir_observation", "observations/**/observation.yaml"),
    ("primitive_pass", "primitives/**/primitive.yaml"),
    ("recipe", "recipes/**/recipe.yaml"),
    ("experience", "experience/**/experience.yaml"),
)

ID_FIELDS = {
    "candidate": "candidate_id",
    "version": "version_id",
    "experiment": "experiment_id",
    "decision": "decision_id",
    "runtime_ir": "ir_id",
    "ir_observation": "observation_id",
    "experience": "experience_id",
}

PATH_CONTRACTS = {
    "candidate": ("candidates", "candidate_id", "candidate.yaml"),
    "version": ("versions", "version_id", "version-manifest.yaml"),
    "experiment": ("experiments", "experiment_id", "experiment.yaml"),
    "decision": ("decisions", "decision_id", "decision.yaml"),
    "runtime_ir": ("ir", "ir_id", "manifest.yaml"),
    "ir_observation": ("observations", "observation_id", "observation.yaml"),
    "experience": ("experience", "experience_id", "experience.yaml"),
}


def _record_files(root: Path) -> list[tuple[str, Path]]:
    records: list[tuple[str, Path]] = []
    for kind, relative in RECORD_LOCATIONS.items():
        records.append((kind, root / relative))
    for kind, pattern in RECORD_PATTERNS:
        records.extend((kind, path) for path in sorted(root.glob(pattern)))
    return records


def _load_record(kind: str, path: Path, root: Path, errors: list[str]) -> Optional[dict[str, Any]]:
    location = path.relative_to(root).as_posix()
    if not path.is_file():
        errors.append(f"missing required {kind} record: {location}")
        return None
    try:
        document = load_yaml_subset(path)
    except (OSError, YamlSubsetError) as exc:
        errors.append(f"{location}: {exc}")
        return None
    if not isinstance(document, dict):
        errors.append(f"{location}: record root must be a mapping")
        return None
    if document.get("record_kind") != kind:
        errors.append(
            f"{location}: record_kind must be {kind!r}, got {document.get('record_kind')!r}"
        )
    if not isinstance(document.get("schema_version"), str):
        errors.append(f"{location}: schema_version must be a string")
    project_id = document.get("project_id")
    if not isinstance(project_id, str) or not project_id.strip():
        errors.append(f"{location}: project_id must be a non-empty string")
    for field in sorted(FORBIDDEN_TOP_LEVEL_FIELDS.get(kind, set())):
        if field in document:
            errors.append(f"{location}: {field!r} belongs to another record owner")
    return document


def _register_id(
    record: dict[str, Any],
    field: str,
    kind: str,
    path: Path,
    root: Path,
    identifiers: dict[str, dict[str, str]],
    errors: list[str],
) -> None:
    value = record.get(field)
    location = path.relative_to(root).as_posix()
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{location}: {field} must be a non-empty string")
        return
    previous = identifiers[kind].get(value)
    if previous is not None:
        errors.append(f"duplicate {kind} ID {value!r}: {previous} and {location}")
        return
    identifiers[kind][value] = location


def _register_versioned_id(
    record: dict[str, Any],
    id_field: str,
    version_field: str,
    kind: str,
    path: Path,
    root: Path,
    identifiers: dict[str, dict[str, str]],
    errors: list[str],
) -> None:
    location = path.relative_to(root).as_posix()
    record_id = record.get(id_field)
    version = record.get(version_field)
    if not isinstance(record_id, str) or not record_id.strip():
        errors.append(f"{location}: {id_field} must be a non-empty string")
        return
    if not isinstance(version, str) or not version.strip():
        errors.append(f"{location}: {version_field} must be a non-empty string")
        return
    key = f"{record_id}@{version}"
    previous = identifiers[kind].get(key)
    if previous is not None:
        errors.append(f"duplicate {kind} ID {key!r}: {previous} and {location}")
        return
    identifiers[kind][key] = location


def _check_path_identity(
    kind: str,
    path: Path,
    record: dict[str, Any],
    root: Path,
    errors: list[str],
) -> None:
    relative = path.relative_to(root)
    location = relative.as_posix()
    parts = relative.parts
    if kind in PATH_CONTRACTS:
        directory, id_field, filename = PATH_CONTRACTS[kind]
        if len(parts) != 3 or parts[0] != directory or parts[2] != filename:
            errors.append(f"{location}: record must use {directory}/<{id_field}>/{filename}")
            return
        if record.get(id_field) != parts[1]:
            errors.append(
                f"{location}: {id_field} {record.get(id_field)!r} differs from directory {parts[1]!r}"
            )
    elif kind in {"primitive_pass", "recipe"}:
        directory = "primitives" if kind == "primitive_pass" else "recipes"
        id_field = "primitive_id" if kind == "primitive_pass" else "recipe_id"
        version_field = "primitive_version" if kind == "primitive_pass" else "recipe_version"
        filename = "primitive.yaml" if kind == "primitive_pass" else "recipe.yaml"
        if len(parts) != 4 or parts[0] != directory or parts[3] != filename:
            errors.append(
                f"{location}: record must use {directory}/<{id_field}>/<{version_field}>/{filename}"
            )
            return
        if record.get(id_field) != parts[1]:
            errors.append(
                f"{location}: {id_field} {record.get(id_field)!r} differs from directory {parts[1]!r}"
            )
        if record.get(version_field) != parts[2]:
            errors.append(
                f"{location}: {version_field} {record.get(version_field)!r} "
                f"differs from directory {parts[2]!r}"
            )


def _is_placeholder(value: str) -> bool:
    return "CHANGE_ME" in value or "NOT_APPLICABLE" in value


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


def _concrete_reference_values(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    return [
        value for value in values
        if isinstance(value, str) and value.strip() and not _is_placeholder(value)
    ]


def _has_concrete_content(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip()) and not _is_placeholder(value)
    if isinstance(value, dict):
        return any(_has_concrete_content(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_concrete_content(item) for item in value)
    return value is not None


def _require_concrete_string(value: Any, location: str, errors: list[str]) -> None:
    if not isinstance(value, str) or not value.strip() or _is_placeholder(value):
        errors.append(f"{location} must be a concrete non-placeholder string")


def _experiment_has_correctness_evidence(record: dict[str, Any]) -> bool:
    observations = record.get("observations")
    correctness = observations.get("correctness") if isinstance(observations, dict) else None
    if not isinstance(correctness, dict):
        return False
    status = correctness.get("status")
    return (
        _has_concrete_content(status)
        and status != "not_run"
        and (
            _has_concrete_content(correctness.get("metrics"))
            or _has_concrete_content(correctness.get("raw_artifacts"))
        )
    )


def _validate_primitive_parameters(
    value: Any,
    location: str,
    errors: list[str],
) -> dict[str, bool]:
    if not isinstance(value, list):
        errors.append(f"{location} must be a list")
        return {}
    result: dict[str, bool] = {}
    for index, parameter in enumerate(value):
        item_location = f"{location}[{index}]"
        if not isinstance(parameter, dict):
            errors.append(f"{item_location} must be a mapping")
            continue
        name = parameter.get("name")
        required = parameter.get("required")
        if not isinstance(name, str) or not name.strip() or _is_placeholder(name):
            errors.append(f"{item_location}.name must be a concrete non-placeholder string")
            continue
        if name in result:
            errors.append(f"{location}: duplicate parameter name {name!r}")
        if not isinstance(required, bool):
            errors.append(f"{item_location}.required must be boolean")
            continue
        _require_non_empty_string(
            parameter.get("description"), f"{item_location}.description", errors
        )
        if not required and "default" not in parameter:
            errors.append(f"{item_location}: optional parameter requires a default")
        result[name] = required
    return result


def _check_recipe_parameter_call(
    parameters: Any,
    contract: dict[str, bool],
    location: str,
    errors: list[str],
) -> None:
    if not isinstance(parameters, dict):
        return
    supplied = set(parameters)
    required = {name for name, is_required in contract.items() if is_required}
    missing = sorted(required - supplied)
    unknown = sorted(supplied - set(contract))
    if missing:
        errors.append(f"{location}: missing required Primitive parameters {missing!r}")
    if unknown:
        errors.append(f"{location}: unknown Primitive parameters {unknown!r}")


def _require_string_list(value: Any, location: str, errors: list[str]) -> None:
    if not isinstance(value, list):
        errors.append(f"{location} must be a list")
        return
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            errors.append(f"{location}[{index}] must be a non-empty string")


def _strip_line_comments(text: str) -> str:
    stripped: list[str] = []
    for line in text.splitlines(keepends=True):
        in_string = False
        escaped = False
        index = 0
        while index < len(line):
            char = line[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == "/" and index + 1 < len(line) and line[index + 1] == "/":
                line = line[:index] + ("\n" if line.endswith("\n") else "")
                break
            index += 1
        stripped.append(line)
    return "".join(stripped)


def _graph_symbols(graph_text: str) -> tuple[set[str], set[str], set[str]]:
    text = _strip_line_comments(graph_text)
    operation_starts = list(
        re.finditer(r'"[A-Za-z_][A-Za-z0-9_.-]*"\s*\(', text)
    )
    ids: list[str] = []
    for index, operation in enumerate(operation_starts):
        end = operation_starts[index + 1].start() if index + 1 < len(operation_starts) else len(text)
        segment = text[operation.start():end]
        attributes_start = segment.find("<{")
        attributes_end = segment.find("}>", attributes_start + 2)
        if attributes_start < 0 or attributes_end < 0:
            continue
        attributes = segment[attributes_start + 2:attributes_end]
        ids.extend(re.findall(r'\bid\s*=\s*"([^"\r\n]+)"', attributes))
    duplicates = {value for value in ids if ids.count(value) > 1}
    result_groups = re.findall(
        r'(?m)^\s*((?:%[A-Za-z_][A-Za-z0-9_.$-]*\s*,\s*)*'
        r'%[A-Za-z_][A-Za-z0-9_.$-]*)\s*=\s*"',
        text,
    )
    results = {
        result.strip()
        for group in result_groups
        for result in group.split(",")
    }
    return set(ids), duplicates, results


def _read_utf8(path: Path, location: str, errors: list[str]) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        errors.append(f"{location}: cannot read UTF-8 text: {exc}")
        return None


def _check_ir_derivation_cycles(
    identifiers: dict[str, dict[str, str]],
    records_by_path: dict[str, dict[str, Any]],
    errors: list[str],
) -> None:
    graph: dict[str, list[str]] = {}
    for ir_id, path in identifiers["runtime_ir"].items():
        provenance = records_by_path[path].get("provenance")
        derived = (
            provenance.get("derived_from_ir_ids", [])
            if isinstance(provenance, dict) else []
        )
        graph[ir_id] = [
            item for item in derived
            if isinstance(item, str) and item in identifiers["runtime_ir"]
        ] if isinstance(derived, list) else []

    visited: set[str] = set()
    active: list[str] = []
    reported: set[tuple[str, ...]] = set()

    def visit(ir_id: str) -> None:
        if ir_id in active:
            start = active.index(ir_id)
            cycle = tuple(active[start:] + [ir_id])
            if cycle not in reported:
                reported.add(cycle)
                errors.append(f"IR derivation cycle: {' -> '.join(cycle)}")
            return
        if ir_id in visited:
            return
        active.append(ir_id)
        for parent in graph.get(ir_id, []):
            visit(parent)
        active.pop()
        visited.add(ir_id)

    for ir_id in sorted(graph):
        visit(ir_id)


def _require_reference(
    value: Any,
    kind: str,
    location: str,
    identifiers: dict[str, dict[str, str]],
    errors: list[str],
) -> None:
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{location}: reference must be a non-empty string")
    elif not _is_placeholder(value) and value not in identifiers[kind]:
        errors.append(f"{location}: unknown {kind} ID {value!r}")


def _require_reference_list(
    values: Any,
    kind: str,
    location: str,
    identifiers: dict[str, dict[str, str]],
    errors: list[str],
) -> None:
    if not isinstance(values, list):
        errors.append(f"{location} must be a list")
        return
    for index, value in enumerate(values):
        _require_reference(value, kind, f"{location}[{index}]", identifiers, errors)


def _require_non_empty_string(value: Any, location: str, errors: list[str]) -> None:
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{location} must be a non-empty string")


def _require_list(value: Any, location: str, errors: list[str]) -> None:
    if not isinstance(value, list):
        errors.append(f"{location} must be a list")


def _require_artifact_paths(
    values: Any,
    location: str,
    root: Path,
    errors: list[str],
    require_non_empty_files: bool = False,
) -> None:
    if not isinstance(values, list):
        errors.append(f"{location} must be a list")
        return
    for index, value in enumerate(values):
        item_location = f"{location}[{index}]"
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{item_location} must be a non-empty relative path")
            continue
        if _is_placeholder(value):
            continue
        problem = _safe_relative_path(value)
        if problem:
            errors.append(f"{item_location} {problem}: {value!r}")
        else:
            artifact = root.joinpath(*PurePosixPath(value).parts)
            if not artifact.is_file():
                errors.append(f"{item_location} artifact does not exist: {value!r}")
            elif require_non_empty_files and artifact.stat().st_size == 0:
                errors.append(f"{item_location} artifact must not be empty: {value!r}")


def _versioned_reference(
    value: Any,
    id_field: str,
    version_field: str,
    kind: str,
    location: str,
    identifiers: dict[str, dict[str, str]],
    errors: list[str],
    require_exists: bool = True,
) -> Optional[str]:
    if not isinstance(value, dict):
        errors.append(f"{location} must be a mapping")
        return None
    record_id = value.get(id_field)
    version = value.get(version_field)
    if not isinstance(record_id, str) or not record_id.strip():
        errors.append(f"{location}.{id_field} must be a non-empty string")
        return None
    if not isinstance(version, str) or not version.strip():
        errors.append(f"{location}.{version_field} must be a non-empty string")
        return None
    key = f"{record_id}@{version}"
    if (
        require_exists
        and not (_is_placeholder(record_id) or _is_placeholder(version))
        and key not in identifiers[kind]
    ):
        errors.append(f"{location}: unknown {kind} ID {key!r}")
    return key


def _candidate_nodes(graph: dict[str, Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    rounds = graph.get("rounds", [])
    if not isinstance(rounds, list):
        return result
    for round_record in rounds:
        if not isinstance(round_record, dict):
            continue
        candidates = round_record.get("candidates", [])
        if isinstance(candidates, list):
            result.extend(item for item in candidates if isinstance(item, dict))
    return result


def _resolve_graph_candidates(
    graph: dict[str, Any],
    root: Path,
    records_by_path: dict[str, dict[str, Any]],
    candidate_ids: set[str],
    errors: list[str],
) -> None:
    for index, node in enumerate(_candidate_nodes(graph)):
        location = f"search graph candidate[{index}]"
        forbidden = {"hypothesis", "changes", "validation_plan", "result", "metrics", "artifacts", "conclusion"}
        for field in sorted(forbidden):
            if field in node:
                errors.append(f"{location}: {field!r} belongs to another record owner")
        candidate_id = node.get("id")
        record_path = node.get("record")
        if not isinstance(candidate_id, str) or not candidate_id:
            continue
        if not isinstance(record_path, str) or not record_path:
            errors.append(f"{location}: record must reference candidate.yaml")
            continue
        posix = PurePosixPath(record_path)
        if posix.is_absolute() or ".." in posix.parts or "\\" in record_path:
            errors.append(f"{location}: unsafe candidate record path {record_path!r}")
            continue
        canonical = records_by_path.get(posix.as_posix())
        if canonical is None:
            errors.append(f"{location}: candidate record does not exist: {record_path!r}")
            continue
        if canonical.get("candidate_id") != candidate_id:
            errors.append(
                f"{location}: node ID {candidate_id!r} differs from candidate record ID "
                f"{canonical.get('candidate_id')!r}"
            )
        if candidate_id not in candidate_ids:
            errors.append(f"{location}: unresolved candidate ID {candidate_id!r}")


def _check_references(
    records: list[tuple[str, Path, dict[str, Any]]],
    identifiers: dict[str, dict[str, str]],
    records_by_path: dict[str, dict[str, Any]],
    root: Path,
    errors: list[str],
    strict: bool,
) -> None:
    recipe_obligations: dict[str, set[str]] = {}
    for recipe_key, recipe_path in identifiers["recipe"].items():
        recipe = records_by_path[recipe_path]
        obligations = recipe.get("backend_obligations", [])
        if isinstance(obligations, list):
            recipe_obligations[recipe_key] = {
                item["obligation_id"]
                for item in obligations
                if isinstance(item, dict)
                and isinstance(item.get("obligation_id"), str)
                and item["obligation_id"].strip()
            }

    ir_operation_ids: dict[str, set[str]] = {}
    ir_dependency_ids: dict[str, set[str]] = {}
    ir_graph_text: dict[str, str] = {}
    for ir_id, manifest_path in identifiers["runtime_ir"].items():
        manifest = records_by_path[manifest_path]
        ir = manifest.get("ir")
        graph_path = ir.get("graph") if isinstance(ir, dict) else None
        if not isinstance(graph_path, str) or _is_placeholder(graph_path):
            continue
        if _safe_relative_path(graph_path):
            continue
        graph_file = root.joinpath(*PurePosixPath(graph_path).parts)
        if not graph_file.is_file():
            continue
        graph_text = _read_utf8(graph_file, f"{manifest_path}: ir.graph", errors)
        if graph_text is None:
            continue
        ir_graph_text[ir_id] = graph_text
        operation_ids, duplicates, dependency_ids = _graph_symbols(graph_text)
        ir_operation_ids[ir_id] = operation_ids
        ir_dependency_ids[ir_id] = dependency_ids
        for duplicate in sorted(duplicates):
            errors.append(f"{manifest_path}: duplicate IR operation ID {duplicate!r}")
        if strict and (not _strip_line_comments(graph_text).strip() or not operation_ids):
            errors.append(
                f"{manifest_path}: complete IR graph requires at least one operation with a stable ID"
            )

    _check_ir_derivation_cycles(identifiers, records_by_path, errors)

    for kind, path, record in records:
        location = path.relative_to(root).as_posix()
        if kind == "experiment":
            subject = record.get("subject")
            if not isinstance(subject, dict):
                errors.append(f"{location}: subject must be a mapping")
                continue
            candidate_id = subject.get("candidate_id")
            if (
                isinstance(candidate_id, str)
                and candidate_id not in identifiers["candidate"]
                and "NOT_APPLICABLE" not in candidate_id
            ):
                errors.append(f"{location}: unknown candidate_id {candidate_id!r}")
            for field in ("baseline_version_id", "candidate_version_id"):
                version_id = subject.get(field)
                if isinstance(version_id, str) and version_id not in identifiers["version"]:
                    if "CHANGE_ME" not in version_id and "NOT_APPLICABLE" not in version_id:
                        errors.append(f"{location}: unknown {field} {version_id!r}")
            if strict:
                for field in ("baseline_version_id", "candidate_version_id"):
                    _require_concrete_string(
                        subject.get(field), f"{location}: subject.{field}", errors
                    )
                contract = record.get("contract")
                if not isinstance(contract, dict):
                    errors.append(f"{location}: complete experiment requires contract mapping")
                else:
                    for field in (
                        "baseline_config", "contract_snapshot",
                        "workload_fingerprint", "comparison_kind",
                    ):
                        _require_concrete_string(
                            contract.get(field), f"{location}: contract.{field}", errors
                        )
                    _require_artifact_paths(
                        [contract.get("contract_snapshot")],
                        f"{location}: contract.contract_snapshot", root, errors,
                        require_non_empty_files=True,
                    )
                execution = record.get("execution")
                if not isinstance(execution, dict):
                    errors.append(f"{location}: complete experiment requires execution mapping")
                else:
                    if not _has_concrete_content(execution.get("commands")):
                        errors.append(f"{location}: complete experiment requires execution.commands")
                    _require_artifact_paths(
                        execution.get("commands"),
                        f"{location}: execution.commands", root, errors,
                        require_non_empty_files=True,
                    )
                    _require_artifact_paths(
                        execution.get("environment_artifacts"),
                        f"{location}: execution.environment_artifacts", root, errors,
                    )
                    for field in (
                        "warmup_policy", "measured_repetition_policy",
                        "comparison_order_or_pairing",
                    ):
                        _require_concrete_string(
                            execution.get(field), f"{location}: execution.{field}", errors
                        )
                observations = record.get("observations")
                if not isinstance(observations, dict):
                    errors.append(f"{location}: complete experiment requires observations mapping")
                else:
                    correctness = observations.get("correctness")
                    performance = observations.get("performance")
                    profiles = observations.get("profiles")
                    if not isinstance(correctness, dict):
                        errors.append(f"{location}: observations.correctness must be a mapping")
                    if not isinstance(performance, dict):
                        errors.append(f"{location}: observations.performance must be a mapping")
                    _require_list(profiles, f"{location}: observations.profiles", errors)
                    correctness_status = (
                        correctness.get("status") if isinstance(correctness, dict) else None
                    )
                    performance_status = (
                        performance.get("status") if isinstance(performance, dict) else None
                    )
                    allowed_correctness = {
                        "not_run", "passed", "failed", "inconclusive", "invalid"
                    }
                    allowed_performance = {
                        "not_run", "measured", "inconclusive", "invalid"
                    }
                    if correctness_status not in allowed_correctness:
                        errors.append(
                            f"{location}: observations.correctness.status must be one of "
                            f"{sorted(allowed_correctness)}"
                        )
                    if performance_status not in allowed_performance:
                        errors.append(
                            f"{location}: observations.performance.status must be one of "
                            f"{sorted(allowed_performance)}"
                        )
                    if isinstance(correctness, dict):
                        _require_artifact_paths(
                            correctness.get("raw_artifacts"),
                            f"{location}: observations.correctness.raw_artifacts",
                            root, errors, require_non_empty_files=True,
                        )
                    if isinstance(performance, dict):
                        _require_artifact_paths(
                            performance.get("raw_artifacts"),
                            f"{location}: observations.performance.raw_artifacts",
                            root, errors, require_non_empty_files=True,
                        )
                    _require_artifact_paths(
                        profiles, f"{location}: observations.profiles", root, errors,
                        require_non_empty_files=True,
                    )
                    correctness_evidence = (
                        _has_concrete_content(correctness_status)
                        and correctness_status != "not_run"
                        and isinstance(correctness, dict)
                        and (
                            _has_concrete_content(correctness.get("metrics"))
                            or _has_concrete_content(correctness.get("raw_artifacts"))
                        )
                    )
                    performance_evidence = (
                        _has_concrete_content(performance_status)
                        and performance_status != "not_run"
                        and isinstance(performance, dict)
                        and (
                            _has_concrete_content(performance.get("raw_samples"))
                            or _has_concrete_content(performance.get("statistics"))
                            or _has_concrete_content(performance.get("raw_artifacts"))
                        )
                    )
                    evidence_bearing = (
                        correctness_evidence
                        or performance_evidence
                        or _has_concrete_content(profiles)
                    )
                    if not evidence_bearing:
                        errors.append(
                            f"{location}: complete experiment requires a correctness, "
                            "performance, or profile observation with canonical evidence"
                        )
                interpretation = record.get("interpretation")
                if not isinstance(interpretation, dict):
                    errors.append(f"{location}: complete experiment requires interpretation mapping")
                else:
                    _require_concrete_string(
                        interpretation.get("summary"),
                        f"{location}: interpretation.summary", errors,
                    )
                    _require_list(
                        interpretation.get("limitations"),
                        f"{location}: interpretation.limitations", errors,
                    )
        elif kind == "candidate":
            if strict:
                _require_concrete_string(
                    record.get("title"), f"{location}: title", errors
                )
                hypothesis = record.get("hypothesis")
                if not isinstance(hypothesis, dict):
                    errors.append(f"{location}: complete candidate requires hypothesis mapping")
                else:
                    _require_concrete_string(
                        hypothesis.get("statement"),
                        f"{location}: hypothesis.statement", errors,
                    )
                    for field in ("expected_observables", "falsifiers"):
                        if not _has_concrete_content(hypothesis.get(field)):
                            errors.append(f"{location}: complete candidate requires hypothesis.{field}")
                change = record.get("change")
                if not isinstance(change, dict):
                    errors.append(f"{location}: complete candidate requires change mapping")
                else:
                    _require_concrete_string(
                        change.get("summary"), f"{location}: change.summary", errors
                    )
            context = record.get("compiler_context")
            if isinstance(context, dict):
                input_ir_id = context.get("input_ir_id")
                if isinstance(input_ir_id, str) and "NOT_APPLICABLE" not in input_ir_id:
                    _require_reference(
                        input_ir_id, "runtime_ir", f"{location}: compiler_context.input_ir_id",
                        identifiers, errors,
                    )
                _require_reference_list(
                    context.get("observation_ids", []), "ir_observation",
                    f"{location}: compiler_context.observation_ids", identifiers, errors,
                )
                recipe = context.get("recipe")
                if isinstance(recipe, dict):
                    recipe_id = recipe.get("recipe_id")
                    recipe_version = recipe.get("recipe_version")
                    if (
                        isinstance(recipe_id, str)
                        and isinstance(recipe_version, str)
                        and "NOT_APPLICABLE" not in recipe_id
                        and "NOT_APPLICABLE" not in recipe_version
                    ):
                        _versioned_reference(
                            recipe, "recipe_id", "recipe_version", "recipe",
                            f"{location}: compiler_context.recipe", identifiers, errors,
                        )
        elif kind == "version":
            if strict:
                implementation = record.get("implementation")
                runtime_contract = record.get("runtime_contract")
                if not isinstance(implementation, dict):
                    errors.append(f"{location}: complete version requires implementation mapping")
                else:
                    for field in ("repository", "commit", "build_identity"):
                        _require_concrete_string(
                            implementation.get(field),
                            f"{location}: implementation.{field}", errors,
                        )
                    if not isinstance(implementation.get("dirty"), bool):
                        errors.append(f"{location}: implementation.dirty must be boolean")
                    _require_list(
                        implementation.get("patch_artifacts"),
                        f"{location}: implementation.patch_artifacts", errors,
                    )
                if not isinstance(runtime_contract, dict):
                    errors.append(f"{location}: complete version requires runtime_contract mapping")
                else:
                    for field in (
                        "baseline_config", "workload_fingerprint", "launch_command",
                        "backend_identity_evidence", "fallback_policy",
                    ):
                        _require_concrete_string(
                            runtime_contract.get(field),
                            f"{location}: runtime_contract.{field}", errors,
                        )
            realization = record.get("compiler_realization")
            if not isinstance(realization, dict) and strict:
                errors.append(f"{location}: compiler_realization must be a mapping")
            elif isinstance(realization, dict):
                target_ir_id = realization.get("target_ir_id")
                realized_ir_id = realization.get("realized_ir_id")
                for field in ("target_ir_id", "realized_ir_id"):
                    ir_id = realization.get(field)
                    if isinstance(ir_id, str) and "NOT_APPLICABLE" not in ir_id:
                        _require_reference(
                            ir_id, "runtime_ir", f"{location}: compiler_realization.{field}",
                            identifiers, errors,
                        )
                realized_obligations = realization.get("realized_backend_obligation_ids", [])
                _require_list(
                    realized_obligations,
                    f"{location}: compiler_realization.realized_backend_obligation_ids",
                    errors,
                )
                target_manifest: Optional[dict[str, Any]] = None
                known: set[str] = set()
                if (
                    isinstance(target_ir_id, str)
                    and target_ir_id in identifiers["runtime_ir"]
                    and isinstance(realized_obligations, list)
                ):
                    target_manifest = records_by_path[identifiers["runtime_ir"][target_ir_id]]
                    target_ir = target_manifest.get("ir")
                    if not isinstance(target_ir, dict) or target_ir.get("state") != "target":
                        errors.append(
                            f"{location}: compiler_realization.target_ir_id must reference target IR"
                        )
                    target_provenance = target_manifest.get("provenance")
                    target_recipe = (
                        target_provenance.get("recipe", {})
                        if isinstance(target_provenance, dict) else {}
                    )
                    if isinstance(target_recipe, dict):
                        target_recipe_id = target_recipe.get("recipe_id")
                        target_recipe_version = target_recipe.get("recipe_version")
                        recipe_key = f"{target_recipe_id}@{target_recipe_version}"
                        known = recipe_obligations.get(recipe_key, set())
                        for obligation_id in realized_obligations:
                            if not isinstance(obligation_id, str) or obligation_id not in known:
                                errors.append(
                                    f"{location}: unknown realized backend obligation "
                                    f"{obligation_id!r} for Recipe {recipe_key!r}"
                                )
                concrete_realized = (
                    isinstance(realized_ir_id, str) and not _is_placeholder(realized_ir_id)
                )
                if concrete_realized:
                    if not isinstance(target_ir_id, str) or _is_placeholder(target_ir_id):
                        errors.append(
                            f"{location}: realized_ir_id requires a concrete target_ir_id"
                        )
                    if realized_ir_id in identifiers["runtime_ir"]:
                        realized_manifest = records_by_path[identifiers["runtime_ir"][realized_ir_id]]
                        realized_ir = realized_manifest.get("ir")
                        realized_state = (
                            realized_ir.get("state") if isinstance(realized_ir, dict) else None
                        )
                        if realized_state not in {"realized", "validated"}:
                            errors.append(
                                f"{location}: realized_ir_id must reference realized or validated IR"
                            )
                        realized_provenance = realized_manifest.get("provenance")
                        source_version_id = (
                            realized_provenance.get("source_version_id")
                            if isinstance(realized_provenance, dict) else None
                        )
                        if source_version_id != record.get("version_id"):
                            errors.append(
                                f"{location}: realized IR provenance.source_version_id "
                                f"must equal version_id {record.get('version_id')!r}"
                            )
                        derived = (
                            realized_provenance.get("derived_from_ir_ids", [])
                            if isinstance(realized_provenance, dict) else []
                        )
                        if target_ir_id not in derived:
                            errors.append(
                                f"{location}: realized IR must derive from target_ir_id {target_ir_id!r}"
                            )
                    if isinstance(realized_obligations, list) and set(realized_obligations) != known:
                        errors.append(
                            f"{location}: realized backend obligations must exactly match "
                            f"target Recipe obligations {sorted(known)!r}"
                        )
                elif realized_obligations:
                    errors.append(
                        f"{location}: realized backend obligations require a concrete realized_ir_id"
                    )
        elif kind == "decision":
            candidate_id = record.get("candidate_id")
            if isinstance(candidate_id, str) and candidate_id not in identifiers["candidate"]:
                if "CHANGE_ME" not in candidate_id:
                    errors.append(f"{location}: unknown candidate_id {candidate_id!r}")
            evidence = record.get("evidence")
            experiment_ids = evidence.get("experiment_ids", []) if isinstance(evidence, dict) else []
            if not isinstance(experiment_ids, list):
                errors.append(f"{location}: evidence.experiment_ids must be a list")
                continue
            for experiment_id in experiment_ids:
                if not isinstance(experiment_id, str) or experiment_id not in identifiers["experiment"]:
                    errors.append(f"{location}: unknown experiment_id {experiment_id!r}")
            if strict:
                _require_concrete_string(
                    candidate_id, f"{location}: candidate_id", errors
                )
                if not _concrete_reference_values(experiment_ids):
                    errors.append(f"{location}: complete decision requires experiment evidence")
                decision = record.get("decision")
                if not isinstance(decision, dict):
                    errors.append(f"{location}: complete decision requires decision mapping")
                else:
                    for field in ("outcome", "reason"):
                        _require_concrete_string(
                            decision.get(field), f"{location}: decision.{field}", errors
                        )
                    _require_list(
                        decision.get("next_actions"),
                        f"{location}: decision.next_actions", errors,
                    )
        elif kind == "runtime_ir":
            ir = record.get("ir")
            ir_state: Optional[str] = None
            if not isinstance(ir, dict):
                errors.append(f"{location}: ir must be a mapping")
            else:
                _require_non_empty_string(ir.get("dialect"), f"{location}: ir.dialect", errors)
                _require_non_empty_string(
                    ir.get("dialect_version"), f"{location}: ir.dialect_version", errors
                )
                state = ir.get("state")
                ir_state = state if isinstance(state, str) else None
                allowed_states = {"observed", "target", "realized", "validated"}
                if not isinstance(state, str) or not state.strip():
                    errors.append(f"{location}: ir.state must be a non-empty string")
                elif "CHANGE_ME" not in state and state not in allowed_states:
                    errors.append(f"{location}: ir.state must be one of {sorted(allowed_states)}")
                graph_path = ir.get("graph")
                if isinstance(graph_path, str) and not _is_placeholder(graph_path):
                    problem = _safe_relative_path(graph_path)
                    if problem:
                        errors.append(f"{location}: ir.graph {problem}: {graph_path!r}")
                    elif not root.joinpath(*PurePosixPath(graph_path).parts).is_file():
                        errors.append(f"{location}: IR graph does not exist: {graph_path!r}")
                    expected_graph = f"ir/{record.get('ir_id')}/graph.c3.mlir"
                    if graph_path != expected_graph:
                        errors.append(
                            f"{location}: ir.graph must be the canonical path {expected_graph!r}"
                        )
                    elif strict and record.get("ir_id") in ir_graph_text:
                        graph_text = ir_graph_text[record["ir_id"]]
                        if "CHANGE_ME" in graph_text:
                            errors.append(f"{location}: IR graph contains unresolved CHANGE_ME placeholders")
                else:
                    errors.append(f"{location}: ir.graph must be a relative path")
            provenance = record.get("provenance")
            recipe_key: Optional[str] = None
            invocations: Any = []
            source_version_id: Any = None
            derived: Any = []
            if not isinstance(provenance, dict):
                errors.append(f"{location}: provenance must be a mapping")
            else:
                source_version_id = provenance.get("source_version_id")
                if isinstance(source_version_id, str) and "NOT_APPLICABLE" not in source_version_id:
                    _require_reference(
                        source_version_id, "version", f"{location}: provenance.source_version_id",
                        identifiers, errors,
                    )
                requires_source_version = (
                    strict and ir_state in {"observed", "target"}
                ) or ir_state in {"realized", "validated"}
                if requires_source_version and (
                    not isinstance(source_version_id, str)
                    or _is_placeholder(source_version_id)
                ):
                    errors.append(
                        f"{location}: {ir_state} IR requires a concrete provenance.source_version_id"
                    )
                derived = provenance.get("derived_from_ir_ids", [])
                _require_reference_list(
                    derived, "runtime_ir", f"{location}: provenance.derived_from_ir_ids",
                    identifiers, errors,
                )
                if isinstance(derived, list) and record.get("ir_id") in derived:
                    errors.append(f"{location}: IR cannot derive from itself")
                recipe = provenance.get("recipe")
                if isinstance(recipe, dict):
                    recipe_id = recipe.get("recipe_id")
                    recipe_version = recipe.get("recipe_version")
                    if (
                        isinstance(recipe_id, str)
                        and isinstance(recipe_version, str)
                        and not _is_placeholder(recipe_id)
                        and not _is_placeholder(recipe_version)
                    ):
                        _versioned_reference(
                            recipe, "recipe_id", "recipe_version", "recipe",
                            f"{location}: provenance.recipe", identifiers, errors,
                        )
                        recipe_key = f"{recipe_id}@{recipe_version}"
                invocations = provenance.get("primitive_invocations", [])
                if not isinstance(invocations, list):
                    errors.append(f"{location}: provenance.primitive_invocations must be a list")
                else:
                    for index, invocation in enumerate(invocations):
                        _versioned_reference(
                            invocation, "primitive_id", "primitive_version", "primitive_pass",
                            f"{location}: provenance.primitive_invocations[{index}]", identifiers, errors,
                        )
            mapping = record.get("mapping")
            source_maps: Any = []
            if not isinstance(mapping, dict):
                errors.append(f"{location}: mapping must be a mapping")
            else:
                _require_reference_list(
                    mapping.get("observation_ids", []), "ir_observation",
                    f"{location}: mapping.observation_ids", identifiers, errors,
                )
                source_maps = mapping.get("source_map_artifacts", [])
                _require_artifact_paths(
                    source_maps, f"{location}: mapping.source_map_artifacts", root, errors,
                    require_non_empty_files=strict,
                )
                if ir_state in {"realized", "validated"} and not _concrete_reference_values(source_maps):
                    errors.append(f"{location}: {ir_state} IR requires concrete source_map_artifacts")

            validation = record.get("validation")
            experiment_ids: Any = []
            if not isinstance(validation, dict):
                errors.append(f"{location}: validation must be a mapping")
            else:
                experiment_ids = validation.get("experiment_ids", [])
                _require_reference_list(
                    experiment_ids, "experiment", f"{location}: validation.experiment_ids",
                    identifiers, errors,
                )
                if ir_state == "validated" and not _concrete_reference_values(experiment_ids):
                    errors.append(f"{location}: validated IR requires concrete validation experiment_ids")
                elif strict and ir_state == "validated":
                    validating_experiments = [
                        records_by_path[identifiers["experiment"][experiment_id]]
                        for experiment_id in _concrete_reference_values(experiment_ids)
                        if experiment_id in identifiers["experiment"]
                    ]
                    if not any(
                        _experiment_has_correctness_evidence(experiment)
                        for experiment in validating_experiments
                    ):
                        errors.append(
                            f"{location}: validated IR requires correctness evidence, "
                            "not only performance or profile evidence"
                        )

            unresolved = record.get("unresolved")
            obligation_ids: Any = []
            if not isinstance(unresolved, dict):
                errors.append(f"{location}: unresolved must be a mapping")
            else:
                _require_list(
                    unresolved.get("unknown_semantics", []),
                    f"{location}: unresolved.unknown_semantics", errors,
                )
                obligation_ids = unresolved.get("backend_obligation_ids", [])
                _require_list(
                    obligation_ids, f"{location}: unresolved.backend_obligation_ids", errors
                )
                if isinstance(obligation_ids, list):
                    known = recipe_obligations.get(recipe_key or "", set())
                    for obligation_id in obligation_ids:
                        if not isinstance(obligation_id, str) or obligation_id not in known:
                            errors.append(
                                f"{location}: unknown unresolved backend obligation "
                                f"{obligation_id!r} for Recipe {recipe_key!r}"
                            )

            if ir_state == "target":
                if recipe_key is None or recipe_key not in identifiers["recipe"]:
                    errors.append(f"{location}: target IR requires a concrete provenance.recipe")
                if not isinstance(invocations, list) or not invocations:
                    errors.append(f"{location}: target IR requires ordered Primitive invocations")
                if not _concrete_reference_values(derived):
                    errors.append(f"{location}: target IR requires a concrete derived_from_ir_ids input")
                if strict and (
                    not isinstance(mapping, dict)
                    or not _concrete_reference_values(mapping.get("observation_ids", []))
                ):
                    errors.append(f"{location}: complete target IR requires observation provenance")
                if recipe_key in identifiers["recipe"] and isinstance(invocations, list):
                    recipe_record = records_by_path[identifiers["recipe"][recipe_key]]
                    recipe_identity = recipe_record.get("identity")
                    if (
                        isinstance(recipe_identity, dict)
                        and recipe_identity.get("maturity") == "deprecated"
                    ):
                        errors.append(f"{location}: target IR cannot use a deprecated Recipe")
                    pipeline = recipe_record.get("pipeline", [])
                    unavailable = [
                        step.get("step_id") for step in pipeline
                        if isinstance(step, dict) and step.get("status") != "available"
                    ] if isinstance(pipeline, list) else []
                    if unavailable:
                        errors.append(
                            f"{location}: target IR Recipe has unavailable pipeline steps {unavailable!r}"
                        )
                    expected_invocations = [
                        f"{step.get('primitive_id')}@{step.get('primitive_version')}"
                        for step in pipeline
                        if isinstance(step, dict) and step.get("status") == "available"
                    ] if isinstance(pipeline, list) else []
                    actual_invocations = [
                        f"{item.get('primitive_id')}@{item.get('primitive_version')}"
                        for item in invocations if isinstance(item, dict)
                    ]
                    if actual_invocations != expected_invocations:
                        errors.append(
                            f"{location}: Primitive invocation order {actual_invocations!r} "
                            f"does not match Recipe pipeline {expected_invocations!r}"
                        )
                    known_obligations = recipe_obligations.get(recipe_key, set())
                    actual_obligations = set(obligation_ids) if isinstance(obligation_ids, list) else set()
                    if actual_obligations != known_obligations:
                        errors.append(
                            f"{location}: target unresolved backend obligations must exactly match "
                            f"Recipe obligations {sorted(known_obligations)!r}"
                        )
            elif ir_state in {"realized", "validated"} and obligation_ids:
                errors.append(f"{location}: {ir_state} IR cannot retain unresolved backend obligations")
            if (
                ir_state in {"realized", "validated"}
                and isinstance(source_version_id, str)
                and source_version_id in identifiers["version"]
            ):
                version_record = records_by_path[identifiers["version"][source_version_id]]
                realization = version_record.get("compiler_realization")
                if not isinstance(realization, dict) or realization.get("realized_ir_id") != record.get("ir_id"):
                    errors.append(
                        f"{location}: source Version must link back through "
                        f"compiler_realization.realized_ir_id"
                    )
        elif kind == "ir_observation":
            subject = record.get("subject")
            if not isinstance(subject, dict):
                errors.append(f"{location}: subject must be a mapping")
            else:
                _require_reference(
                    subject.get("ir_id"), "runtime_ir", f"{location}: subject.ir_id",
                    identifiers, errors,
                )
                subject_ir_id = subject.get("ir_id")
                if strict and (
                    not isinstance(subject_ir_id, str) or _is_placeholder(subject_ir_id)
                ):
                    errors.append(f"{location}: complete observation requires a concrete subject.ir_id")
                _require_reference_list(
                    subject.get("experiment_ids", []), "experiment",
                    f"{location}: subject.experiment_ids",
                    identifiers, errors,
                )
                if strict and not _concrete_reference_values(subject.get("experiment_ids", [])):
                    errors.append(f"{location}: complete observation requires experiment evidence")
                if (
                    strict
                    and isinstance(subject_ir_id, str)
                    and subject_ir_id in identifiers["runtime_ir"]
                ):
                    subject_manifest = records_by_path[
                        identifiers["runtime_ir"][subject_ir_id]
                    ]
                    subject_provenance = subject_manifest.get("provenance")
                    source_version_id = (
                        subject_provenance.get("source_version_id")
                        if isinstance(subject_provenance, dict) else None
                    )
                    if isinstance(source_version_id, str) and not _is_placeholder(source_version_id):
                        for experiment_id in _concrete_reference_values(
                            subject.get("experiment_ids", [])
                        ):
                            if experiment_id not in identifiers["experiment"]:
                                continue
                            experiment = records_by_path[
                                identifiers["experiment"][experiment_id]
                            ]
                            experiment_subject = experiment.get("subject")
                            experiment_versions = {
                                experiment_subject.get("baseline_version_id"),
                                experiment_subject.get("candidate_version_id"),
                            } if isinstance(experiment_subject, dict) else set()
                            if source_version_id not in experiment_versions:
                                errors.append(
                                    f"{location}: experiment {experiment_id!r} does not "
                                    f"measure IR source Version {source_version_id!r}"
                                )
            anchors = record.get("anchors")
            if not isinstance(anchors, dict):
                errors.append(f"{location}: anchors must be a mapping")
            else:
                operation_ids = anchors.get("operation_ids", [])
                dependency_ids = anchors.get("dependency_ids", [])
                _require_string_list(operation_ids, f"{location}: anchors.operation_ids", errors)
                _require_string_list(dependency_ids, f"{location}: anchors.dependency_ids", errors)
                if strict and not (
                    _has_concrete_content(operation_ids) or _has_concrete_content(dependency_ids)
                ):
                    errors.append(f"{location}: complete observation requires at least one IR anchor")
                subject_ir_id = subject.get("ir_id") if isinstance(subject, dict) else None
                known_operations = ir_operation_ids.get(subject_ir_id, set())
                if isinstance(operation_ids, list) and subject_ir_id in ir_operation_ids:
                    for operation_id in operation_ids:
                        if isinstance(operation_id, str) and operation_id not in known_operations:
                            errors.append(
                                f"{location}: unknown operation anchor {operation_id!r} "
                                f"in IR {subject_ir_id!r}"
                            )
                known_dependencies = ir_dependency_ids.get(subject_ir_id, set())
                if isinstance(dependency_ids, list) and subject_ir_id in ir_dependency_ids:
                    for dependency_id in dependency_ids:
                        if isinstance(dependency_id, str) and dependency_id not in known_dependencies:
                            errors.append(
                                f"{location}: unknown dependency anchor {dependency_id!r} "
                                f"in IR {subject_ir_id!r}"
                            )
            diagnostics = record.get("diagnostics")
            if not isinstance(diagnostics, dict):
                errors.append(f"{location}: diagnostics must be a mapping")
            else:
                signatures = diagnostics.get("signatures", [])
                _require_list(signatures, f"{location}: diagnostics.signatures", errors)
                _require_non_empty_string(
                    diagnostics.get("summary"), f"{location}: diagnostics.summary", errors
                )
                _require_list(
                    diagnostics.get("competing_explanations", []),
                    f"{location}: diagnostics.competing_explanations", errors,
                )
                _require_non_empty_string(
                    diagnostics.get("uncertainty"), f"{location}: diagnostics.uncertainty", errors
                )
                if strict and not _has_concrete_content(signatures):
                    errors.append(f"{location}: complete observation requires diagnostic signatures")
                if strict:
                    _require_concrete_string(
                        diagnostics.get("summary"), f"{location}: diagnostics.summary", errors
                    )
                    _require_concrete_string(
                        diagnostics.get("uncertainty"), f"{location}: diagnostics.uncertainty", errors
                    )
        elif kind == "primitive_pass":
            identity = record.get("identity")
            implementation = record.get("implementation")
            maturity = identity.get("maturity") if isinstance(identity, dict) else None
            status = implementation.get("status") if isinstance(implementation, dict) else None
            allowed_maturity = {"experimental", "reviewed", "stable", "deprecated"}
            allowed_status = {"contract_only", "executable", "deprecated"}
            if not isinstance(identity, dict):
                errors.append(f"{location}: identity must be a mapping")
            else:
                _require_non_empty_string(identity.get("name"), f"{location}: identity.name", errors)
                _require_non_empty_string(
                    identity.get("summary"), f"{location}: identity.summary", errors
                )
            if maturity not in allowed_maturity:
                errors.append(
                    f"{location}: identity.maturity must be one of {sorted(allowed_maturity)}"
                )
            if not isinstance(implementation, dict):
                errors.append(f"{location}: implementation must be a mapping")
            if status not in allowed_status:
                errors.append(
                    f"{location}: implementation.status must be one of {sorted(allowed_status)}"
                )
            if status == "executable":
                entrypoint = implementation.get("entrypoint") if isinstance(implementation, dict) else None
                if not isinstance(entrypoint, str) or not entrypoint.strip() or _is_placeholder(entrypoint):
                    errors.append(f"{location}: executable Primitive requires an implementation.entrypoint")
                source_version_id = implementation.get("source_version_id")
                _require_reference(
                    source_version_id, "version", f"{location}: implementation.source_version_id",
                    identifiers, errors,
                )
                if strict and (
                    not isinstance(source_version_id, str) or _is_placeholder(source_version_id)
                ):
                    errors.append(
                        f"{location}: executable Primitive requires a concrete implementation.source_version_id"
                    )
            if strict and isinstance(identity, dict):
                _require_concrete_string(identity.get("name"), f"{location}: identity.name", errors)
                _require_concrete_string(
                    identity.get("summary"), f"{location}: identity.summary", errors
                )
            contract = record.get("ir_contract")
            if not isinstance(contract, dict):
                errors.append(f"{location}: ir_contract must be a mapping")
            else:
                _require_non_empty_string(
                    contract.get("input_dialect"), f"{location}: ir_contract.input_dialect", errors
                )
                _require_non_empty_string(
                    contract.get("output_dialect"), f"{location}: ir_contract.output_dialect", errors
                )
                for field in (
                    "match", "preconditions", "rewrite_effects",
                    "preserved_invariants", "invalidated_analyses", "proof_obligations",
                    "fail_closed_when",
                ):
                    _require_list(
                        contract.get(field), f"{location}: ir_contract.{field}", errors
                    )
                _validate_primitive_parameters(
                    contract.get("parameters"), f"{location}: ir_contract.parameters", errors
                )
                if strict:
                    _require_concrete_string(
                        contract.get("input_dialect"),
                        f"{location}: ir_contract.input_dialect", errors,
                    )
                    _require_concrete_string(
                        contract.get("output_dialect"),
                        f"{location}: ir_contract.output_dialect", errors,
                    )
                    for field in ("match", "rewrite_effects", "preserved_invariants", "proof_obligations", "fail_closed_when"):
                        if not _has_concrete_content(contract.get(field)):
                            errors.append(f"{location}: complete Primitive requires ir_contract.{field}")
            requirements = record.get("validation_requirements")
            if not isinstance(requirements, dict):
                errors.append(f"{location}: validation_requirements must be a mapping")
            else:
                for field in (
                    "positive_match", "negative_match", "fail_closed",
                    "idempotence_or_repeatability", "composition",
                ):
                    _require_list(
                        requirements.get(field),
                        f"{location}: validation_requirements.{field}", errors,
                    )
                _require_non_empty_string(
                    requirements.get("independent_review"),
                    f"{location}: validation_requirements.independent_review", errors,
                )
                if strict:
                    _require_concrete_string(
                        requirements.get("independent_review"),
                        f"{location}: validation_requirements.independent_review", errors,
                    )
                if strict and status in {"contract_only", "executable"}:
                    for field in (
                        "positive_match", "negative_match", "fail_closed",
                        "idempotence_or_repeatability",
                    ):
                        if not _has_concrete_content(requirements.get(field)):
                            errors.append(
                                f"{location}: complete Primitive requires validation_requirements.{field}"
                            )
        elif kind == "recipe":
            identity = record.get("identity")
            if not isinstance(identity, dict):
                errors.append(f"{location}: identity must be a mapping")
            else:
                for field in ("name", "retrieval_summary", "scope", "maturity"):
                    _require_non_empty_string(
                        identity.get(field), f"{location}: identity.{field}", errors
                    )
                scope = identity.get("scope")
                if scope not in {"specialized", "general"}:
                    errors.append(f"{location}: identity.scope must be specialized or general")
                maturity = identity.get("maturity")
                if maturity not in {"proposed", "reviewed", "stable", "deprecated"}:
                    errors.append(
                        f"{location}: identity.maturity must be proposed, reviewed, stable, or deprecated"
                    )
                if strict:
                    _require_concrete_string(
                        identity.get("name"), f"{location}: identity.name", errors
                    )
                    _require_concrete_string(
                        identity.get("retrieval_summary"),
                        f"{location}: identity.retrieval_summary", errors,
                    )
            description = record.get("description")
            if not isinstance(description, dict):
                errors.append(f"{location}: description must be a mapping")
            else:
                for field in ("function", "mechanism", "traceability"):
                    _require_non_empty_string(
                        description.get(field), f"{location}: description.{field}", errors
                    )
                    if strict:
                        _require_concrete_string(
                            description.get(field), f"{location}: description.{field}", errors
                        )
            selection = record.get("selection")
            if not isinstance(selection, dict):
                errors.append(f"{location}: selection must be a mapping")
            else:
                for field in (
                    "applicable_when", "not_applicable_when",
                    "required_diagnostic_signatures", "optional_diagnostic_signatures",
                ):
                    _require_list(
                        selection.get(field), f"{location}: selection.{field}", errors
                    )
                if strict and not _has_concrete_content(selection.get("applicable_when")):
                    errors.append(f"{location}: complete Recipe requires selection.applicable_when")
            pipeline = record.get("pipeline")
            if not isinstance(pipeline, list) or not pipeline:
                errors.append(f"{location}: pipeline must be a non-empty list")
            else:
                step_ids: set[str] = set()
                for index, step in enumerate(pipeline):
                    step_location = f"{location}: pipeline[{index}]"
                    if not isinstance(step, dict):
                        errors.append(f"{step_location} must be a mapping")
                        continue
                    step_id = step.get("step_id")
                    if not isinstance(step_id, str) or not step_id.strip():
                        errors.append(f"{step_location}.step_id must be a non-empty string")
                    elif step_id in step_ids:
                        errors.append(f"{location}: duplicate pipeline step_id {step_id!r}")
                    else:
                        step_ids.add(step_id)
                    _require_non_empty_string(
                        step.get("purpose"), f"{step_location}.purpose", errors
                    )
                    if strict:
                        _require_concrete_string(
                            step.get("purpose"), f"{step_location}.purpose", errors
                        )
                    if not isinstance(step.get("parameters"), dict):
                        errors.append(f"{step_location}.parameters must be a mapping")
                    expected_effects = step.get("expected_ir_effects")
                    _require_list(expected_effects, f"{step_location}.expected_ir_effects", errors)
                    if strict and not _has_concrete_content(expected_effects):
                        errors.append(f"{step_location}: complete step requires expected_ir_effects")
                    status = step.get("status")
                    if status not in {"available", "missing", "deprecated"}:
                        errors.append(f"{step_location}.status must be available, missing, or deprecated")
                        continue
                    key = _versioned_reference(
                        step, "primitive_id", "primitive_version", "primitive_pass",
                        step_location, identifiers, errors,
                        require_exists=status != "missing",
                    )
                    if strict:
                        _require_concrete_string(
                            step.get("primitive_id"),
                            f"{step_location}.primitive_id", errors,
                        )
                        _require_concrete_string(
                            step.get("primitive_version"),
                            f"{step_location}.primitive_version", errors,
                        )
                    if status == "available" and key in identifiers["primitive_pass"]:
                        primitive = records_by_path[identifiers["primitive_pass"][key]]
                        implementation = primitive.get("implementation", {})
                        if not isinstance(implementation, dict) or implementation.get("status") != "executable":
                            errors.append(f"{step_location}: available Primitive {key!r} is not executable")
                        primitive_identity = primitive.get("identity")
                        if (
                            isinstance(primitive_identity, dict)
                            and primitive_identity.get("maturity") == "deprecated"
                        ):
                            errors.append(f"{step_location}: available Primitive {key!r} is deprecated")
                        primitive_contract = primitive.get("ir_contract")
                        declared_parameters = _validate_primitive_parameters(
                            primitive_contract.get("parameters")
                            if isinstance(primitive_contract, dict) else None,
                            f"{step_location}: referenced Primitive parameters",
                            errors,
                        )
                        _check_recipe_parameter_call(
                            step.get("parameters"), declared_parameters,
                            f"{step_location}.parameters", errors,
                        )
                    if status == "missing" and not isinstance(step.get("missing_contract"), dict):
                        errors.append(f"{step_location}: missing step requires missing_contract")
                    elif status == "missing":
                        missing_contract = step["missing_contract"]
                        _require_non_empty_string(
                            missing_contract.get("required_action"),
                            f"{step_location}.missing_contract.required_action", errors,
                        )
                        _require_list(
                            missing_contract.get("required_preconditions"),
                            f"{step_location}.missing_contract.required_preconditions", errors,
                        )
                        _require_list(
                            missing_contract.get("required_proof_obligations"),
                            f"{step_location}.missing_contract.required_proof_obligations", errors,
                        )
                        if strict:
                            _require_concrete_string(
                                missing_contract.get("required_action"),
                                f"{step_location}.missing_contract.required_action", errors,
                            )
                            for field in ("required_preconditions", "required_proof_obligations"):
                                if not _has_concrete_content(missing_contract.get(field)):
                                    errors.append(
                                        f"{step_location}: complete missing contract requires {field}"
                                    )
            obligations = record.get("backend_obligations", [])
            if not isinstance(obligations, list):
                errors.append(f"{location}: backend_obligations must be a list")
            else:
                obligation_ids: set[str] = set()
                for index, obligation in enumerate(obligations):
                    obligation_location = f"{location}: backend_obligations[{index}]"
                    if not isinstance(obligation, dict):
                        errors.append(f"{obligation_location} must be a mapping")
                        continue
                    obligation_id = obligation.get("obligation_id")
                    if not isinstance(obligation_id, str) or not obligation_id.strip():
                        errors.append(f"{obligation_location}.obligation_id must be a non-empty string")
                    elif obligation_id in obligation_ids:
                        errors.append(f"{location}: duplicate backend obligation {obligation_id!r}")
                    else:
                        obligation_ids.add(obligation_id)
                    _require_non_empty_string(
                        obligation.get("description"),
                        f"{obligation_location}.description", errors,
                    )
                    _require_list(
                        obligation.get("targets"), f"{obligation_location}.targets", errors
                    )
                    _require_list(
                        obligation.get("acceptance_conditions"),
                        f"{obligation_location}.acceptance_conditions", errors,
                    )
                    if strict:
                        _require_concrete_string(
                            obligation_id, f"{obligation_location}.obligation_id", errors
                        )
                        _require_concrete_string(
                            obligation.get("description"),
                            f"{obligation_location}.description", errors,
                        )
                        for field in ("targets", "acceptance_conditions"):
                            if not _has_concrete_content(obligation.get(field)):
                                errors.append(
                                    f"{obligation_location}: complete obligation requires {field}"
                                )
            validation_obligations = record.get("validation_obligations")
            if not isinstance(validation_obligations, dict):
                errors.append(f"{location}: validation_obligations must be a mapping")
            else:
                for field in (
                    "ir_transform", "target_to_realized_ir", "semantic_correctness",
                    "runtime_safety", "endpoint_performance", "independent_review",
                ):
                    value = validation_obligations.get(field)
                    _require_list(value, f"{location}: validation_obligations.{field}", errors)
                    if strict and not _has_concrete_content(value):
                        errors.append(
                            f"{location}: complete Recipe requires validation_obligations.{field}"
                        )
            failure_handling = record.get("failure_handling")
            if not isinstance(failure_handling, dict):
                errors.append(f"{location}: failure_handling must be a mapping")
            else:
                _require_list(
                    failure_handling.get("alternatives"),
                    f"{location}: failure_handling.alternatives", errors,
                )
                _require_list(
                    failure_handling.get("interpretation_questions"),
                    f"{location}: failure_handling.interpretation_questions", errors,
                )
                _require_non_empty_string(
                    failure_handling.get("rollback"), f"{location}: failure_handling.rollback", errors
                )
                if strict:
                    _require_concrete_string(
                        failure_handling.get("rollback"),
                        f"{location}: failure_handling.rollback", errors,
                    )
        elif kind == "experience":
            conclusion = record.get("conclusion")
            if not isinstance(conclusion, dict):
                errors.append(f"{location}: conclusion must be a mapping")
            else:
                for field in ("title", "statement", "scope", "maturity"):
                    _require_non_empty_string(
                        conclusion.get(field), f"{location}: conclusion.{field}", errors
                    )
                    if strict:
                        _require_concrete_string(
                            conclusion.get(field), f"{location}: conclusion.{field}", errors
                        )
            applicability = record.get("applicability")
            if not isinstance(applicability, dict):
                errors.append(f"{location}: applicability must be a mapping")
            else:
                for field in ("applies_when", "invalidated_when", "transfer_checks"):
                    value = applicability.get(field)
                    _require_list(value, f"{location}: applicability.{field}", errors)
                    if strict and not _has_concrete_content(value):
                        errors.append(
                            f"{location}: complete experience requires applicability.{field}"
                        )
            refs = record.get("references")
            if not isinstance(refs, dict):
                errors.append(f"{location}: references must be a mapping")
                continue
            recipe_reference = refs.get("recipe")
            _versioned_reference(
                recipe_reference, "recipe_id", "recipe_version", "recipe",
                f"{location}: references.recipe", identifiers, errors,
            )
            if strict and isinstance(recipe_reference, dict):
                _require_concrete_string(
                    recipe_reference.get("recipe_id"),
                    f"{location}: references.recipe.recipe_id", errors,
                )
                _require_concrete_string(
                    recipe_reference.get("recipe_version"),
                    f"{location}: references.recipe.recipe_version", errors,
                )
            primitives = refs.get("primitive_passes", [])
            if not isinstance(primitives, list):
                errors.append(f"{location}: references.primitive_passes must be a list")
            else:
                for index, primitive in enumerate(primitives):
                    _versioned_reference(
                        primitive, "primitive_id", "primitive_version", "primitive_pass",
                        f"{location}: references.primitive_passes[{index}]", identifiers, errors,
                    )
            for field, target_kind in (
                ("ir_ids", "runtime_ir"),
                ("observation_ids", "ir_observation"),
                ("candidate_ids", "candidate"),
                ("version_ids", "version"),
                ("experiment_ids", "experiment"),
                ("decision_ids", "decision"),
            ):
                _require_reference_list(
                    refs.get(field, []), target_kind, f"{location}: references.{field}",
                    identifiers, errors,
                )
            if strict:
                evidence_fields = (
                    "observation_ids", "experiment_ids", "decision_ids"
                )
                concrete_evidence = [
                    value
                    for field in evidence_fields
                    for value in _concrete_reference_values(refs.get(field, []))
                ]
                if not concrete_evidence:
                    errors.append(
                        f"{location}: complete experience requires canonical evidence references"
                    )
            narrative = refs.get("narrative")
            if not isinstance(narrative, str) or not narrative.strip():
                errors.append(f"{location}: references.narrative must be a relative path")
            elif not _is_placeholder(narrative):
                problem = _safe_relative_path(narrative)
                if problem:
                    errors.append(f"{location}: references.narrative {problem}: {narrative!r}")
                elif not root.joinpath(*PurePosixPath(narrative).parts).is_file():
                    errors.append(f"{location}: experience narrative does not exist: {narrative!r}")
                else:
                    expected_narrative = f"experience/{record.get('experience_id')}/conclusion.md"
                    if narrative != expected_narrative:
                        errors.append(
                            f"{location}: references.narrative must be {expected_narrative!r}"
                        )
                    elif strict:
                        narrative_text = _read_utf8(
                            root.joinpath(*PurePosixPath(narrative).parts),
                            f"{location}: references.narrative", errors,
                        )
                        if narrative_text is not None and not _has_concrete_content(narrative_text):
                            errors.append(
                                f"{location}: experience narrative must contain concrete content"
                            )


def validate_workspace(root: Path, strict: bool = False) -> list[str]:
    root = root.expanduser().resolve()
    errors: list[str] = []
    loaded: list[tuple[str, Path, dict[str, Any]]] = []
    records_by_path: dict[str, dict[str, Any]] = {}
    project_ids: dict[str, str] = {}
    identifiers: dict[str, dict[str, str]] = {
        "candidate": {},
        "version": {},
        "experiment": {},
        "decision": {},
        "runtime_ir": {},
        "ir_observation": {},
        "primitive_pass": {},
        "recipe": {},
        "experience": {},
    }

    for kind, path in _record_files(root):
        record = _load_record(kind, path, root, errors)
        if record is None:
            continue
        location = path.relative_to(root).as_posix()
        loaded.append((kind, path, record))
        records_by_path[location] = record
        _check_path_identity(kind, path, record, root, errors)
        if strict:
            incomplete = _incomplete_paths(record)
            if incomplete:
                errors.append(
                    f"{location}: unresolved CHANGE_ME placeholders at {', '.join(incomplete)}"
                )
        if isinstance(record.get("project_id"), str):
            project_ids[location] = record["project_id"]
        if kind in ID_FIELDS:
            _register_id(record, ID_FIELDS[kind], kind, path, root, identifiers, errors)
        elif kind == "primitive_pass":
            _register_versioned_id(
                record, "primitive_id", "primitive_version", kind,
                path, root, identifiers, errors,
            )
        elif kind == "recipe":
            _register_versioned_id(
                record, "recipe_id", "recipe_version", kind,
                path, root, identifiers, errors,
            )

    if project_ids:
        expected = next(iter(project_ids.values()))
        for location, project_id in project_ids.items():
            if project_id != expected:
                errors.append(
                    f"{location}: project_id {project_id!r} differs from {expected!r}"
                )

    graph_record = records_by_path.get("search/search-graph.yaml")
    if graph_record is not None:
        errors.extend(validate_graph(graph_record, root, check_paths_exist=True))
        _resolve_graph_candidates(
            graph_record,
            root,
            records_by_path,
            set(identifiers["candidate"]),
            errors,
        )
    _check_references(loaded, identifiers, records_by_path, root, errors, strict)
    return errors


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="reject incomplete placeholders and enforce completion contracts",
    )
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    errors = validate_workspace(args.workspace, strict=args.strict)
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
