#!/usr/bin/env python3
"""Validate Ariadne record ownership and cross-record references."""

from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
from typing import Any, Optional

from validate_search_graph import YamlSubsetError, load_yaml_subset, validate_graph


RECORD_LOCATIONS = {
    "baseline_contract": "baseline/baseline-config.yaml",
    "search_graph": "search/search-graph.yaml",
}

FORBIDDEN_TOP_LEVEL_FIELDS = {
    "candidate": {"implementation", "observations", "performance", "correctness", "decision", "result", "profiles"},
    "version": {"hypothesis", "observations", "performance", "correctness", "decision", "result", "candidate_records"},
    "experiment": {"hypothesis", "implementation", "decision", "outcome"},
    "decision": {"hypothesis", "implementation", "observations", "performance", "correctness", "metrics", "profiles"},
}


def _record_files(root: Path) -> list[tuple[str, Path]]:
    records: list[tuple[str, Path]] = []
    for kind, relative in RECORD_LOCATIONS.items():
        records.append((kind, root / relative))
    patterns = (
        ("candidate", "candidates/*/candidate.yaml"),
        ("version", "versions/*/version-manifest.yaml"),
        ("experiment", "experiments/*/experiment.yaml"),
        ("decision", "decisions/*/decision.yaml"),
    )
    for kind, pattern in patterns:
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
    root: Path,
    errors: list[str],
) -> None:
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


def validate_workspace(root: Path) -> list[str]:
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
    }
    id_fields = {
        "candidate": "candidate_id",
        "version": "version_id",
        "experiment": "experiment_id",
        "decision": "decision_id",
    }

    for kind, path in _record_files(root):
        record = _load_record(kind, path, root, errors)
        if record is None:
            continue
        location = path.relative_to(root).as_posix()
        loaded.append((kind, path, record))
        records_by_path[location] = record
        if isinstance(record.get("project_id"), str):
            project_ids[location] = record["project_id"]
        if kind in id_fields:
            _register_id(record, id_fields[kind], kind, path, root, identifiers, errors)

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
    _check_references(loaded, identifiers, root, errors)
    return errors


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    errors = validate_workspace(args.workspace)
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
