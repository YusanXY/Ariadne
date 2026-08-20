#!/usr/bin/env python3
"""Create a deterministic, lightweight E2E optimization record workspace."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Optional


SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_DIR = SCRIPT_DIR.parent
ASSET_DIR = SKILL_DIR / "assets"
PROJECT_ID_RE = re.compile(r"^[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*$")
UTC_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")

TEMPLATE_OUTPUTS = {
    "baseline-config.template.yaml": Path("baseline/baseline-config.yaml"),
    "search-graph.template.yaml": Path("search/search-graph.yaml"),
    "version-manifest.template.yaml": Path("versions/baseline/version-manifest.yaml"),
}

EMPTY_DIRECTORIES = (
    "baseline/logs",
    "candidates",
    "experiments",
    "decisions",
    "ir",
    "observations",
    "primitives",
    "recipes",
    "backend/targets",
    "backend/frameworks",
    "backend/patterns",
    "backend/capsules",
    "backend/tasks",
    "backend/plans",
    "backend/results",
    "backend/tuning",
    "results",
    "experience",
    "search/snapshots",
)


def _utc(value: str) -> str:
    if not UTC_RE.fullmatch(value):
        raise argparse.ArgumentTypeError("must use UTC YYYY-MM-DDTHH:MM:SSZ")
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise argparse.ArgumentTypeError("invalid calendar timestamp") from exc
    return value


def _project_id(value: str) -> str:
    if not PROJECT_ID_RE.fullmatch(value):
        raise argparse.ArgumentTypeError(f"must match {PROJECT_ID_RE.pattern}")
    return value


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New workspace directory; it must not exist")
    parser.add_argument("--project-id", required=True, type=_project_id)
    parser.add_argument(
        "--created-at", type=_utc, default="1970-01-01T00:00:00Z",
        help="Deterministic initial UTC timestamp (default: epoch placeholder)",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable result")
    return parser.parse_args(argv)


def _render(template: Path, project_id: str, created_at: str) -> str:
    text = template.read_text(encoding="utf-8")
    text = text.replace("CHANGE_ME_PROJECT_ID", project_id)
    text = text.replace("1970-01-01T00:00:00Z", created_at)
    if template.name == "version-manifest.template.yaml":
        text = text.replace("CHANGE_ME_VERSION_ID", "baseline")
    return text


def initialize(destination: Path, project_id: str, created_at: str) -> list[str]:
    destination = destination.expanduser().resolve()
    if destination.exists():
        raise FileExistsError(
            f"refusing to modify existing path {destination}; choose a new directory"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    missing = [name for name in TEMPLATE_OUTPUTS if not (ASSET_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(f"skill assets are incomplete: {missing}")

    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.init-", dir=str(destination.parent))
    )
    created: list[str] = []
    try:
        for relative in EMPTY_DIRECTORIES:
            (staging / relative).mkdir(parents=True, exist_ok=True)
        for template_name, relative in TEMPLATE_OUTPUTS.items():
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            rendered = _render(ASSET_DIR / template_name, project_id, created_at)
            target.write_text(rendered, encoding="utf-8", newline="\n")
            created.append(relative.as_posix())

        # Import the sibling module only after files exist. Validation checks
        # serialization safety and basic record structure before the atomic move.
        sys.path.insert(0, str(SCRIPT_DIR))
        previous_dont_write_bytecode = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            from validate_search_graph import load_yaml_subset, validate_graph
            from validate_workspace import validate_workspace
        finally:
            sys.dont_write_bytecode = previous_dont_write_bytecode
            sys.path.pop(0)
        graph_path = staging / "search/search-graph.yaml"
        validation_errors = validate_graph(load_yaml_subset(graph_path), staging)
        validation_errors.extend(validate_workspace(staging))
        if validation_errors:
            formatted = "\n".join(f"- {item}" for item in validation_errors)
            raise RuntimeError(f"generated search graph failed validation:\n{formatted}")

        os.replace(staging, destination)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return sorted(created)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    try:
        created = initialize(args.destination, args.project_id, args.created_at)
    except (OSError, RuntimeError) as exc:
        result = {"ok": False, "destination": str(args.destination), "error": str(exc)}
        if args.json:
            print(json.dumps(result, indent=2, sort_keys=True))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    result = {
        "ok": True,
        "destination": str(args.destination.expanduser().resolve()),
        "project_id": args.project_id,
        "created_at": args.created_at,
        "files": created,
        "next_steps": [
            "Resolve each CHANGE_ME in baseline/baseline-config.yaml by filling, removing, or marking it not_applicable with the user.",
            "Ask the user to define correctness and performance validation rules.",
            "Use search/search-graph.yaml only for search topology and workflow state.",
            "Create candidate, version, experiment, and decision records from their assets; do not copy facts between owners.",
            "Translate relevant execution into C3-REIR, correlate canonical evidence through observation records, then retrieve or create a Recipe.",
            "Keep strict IR actions in Primitive records; mark missing Recipe steps explicitly and track backend realization separately from IR transformation.",
            "For delegated realization, freeze a Lowering Task, create a Plan/Result, and tune only inside a Session whose dimensions cannot change target semantics.",
            "Validate backend records independently with scripts/validate_backend_workspace.py.",
            "Store profiler captures below the corresponding candidate, reference them from experiment records, and write one reusable conclusion per experience entry.",
        ],
    }
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(f"INITIALIZED: {result['destination']}")
        for item in created:
            print(f"- {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
