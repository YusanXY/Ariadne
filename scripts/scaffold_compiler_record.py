#!/usr/bin/env python3
"""Create one C3 compiler record from Ariadne's canonical templates."""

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

from validate_search_graph import load_yaml_subset
from validate_workspace import validate_workspace


SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_DIR = SCRIPT_DIR.parent
ASSET_DIR = SKILL_DIR / "assets"
ID_RE = re.compile(r"^[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*$")
VERSION_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:-[a-z0-9.-]+)?$")
UTC_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")

KINDS = {
    "ir": {
        "relative": "ir/{id}",
        "files": {
            "runtime-ir-manifest.template.yaml": "manifest.yaml",
            "runtime-ir-graph.template.c3.mlir": "graph.c3.mlir",
        },
    },
    "observation": {
        "relative": "observations/{id}",
        "files": {"ir-observation.template.yaml": "observation.yaml"},
    },
    "primitive": {
        "relative": "primitives/{id}/{version}",
        "files": {"primitive-pass.template.yaml": "primitive.yaml"},
        "versioned": True,
    },
    "recipe": {
        "relative": "recipes/{id}/{version}",
        "files": {"agentic-recipe.template.yaml": "recipe.yaml"},
        "versioned": True,
    },
    "experience": {
        "relative": "experience/{id}",
        "files": {
            "experience-entry.template.yaml": "experience.yaml",
            "experience-conclusion.template.md": "conclusion.md",
        },
    },
}


def _utc(value: str) -> str:
    if not UTC_RE.fullmatch(value):
        raise argparse.ArgumentTypeError("must use UTC YYYY-MM-DDTHH:MM:SSZ")
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise argparse.ArgumentTypeError("invalid calendar timestamp") from exc
    return value


def _identifier(value: str) -> str:
    if not ID_RE.fullmatch(value):
        raise argparse.ArgumentTypeError(f"must match {ID_RE.pattern}")
    return value


def _version(value: str) -> str:
    if not VERSION_RE.fullmatch(value):
        raise argparse.ArgumentTypeError(f"must match {VERSION_RE.pattern}")
    return value


def _project_id(workspace: Path) -> str:
    baseline = load_yaml_subset(workspace / "baseline/baseline-config.yaml")
    project_id = baseline.get("project_id") if isinstance(baseline, dict) else None
    if not isinstance(project_id, str) or not project_id.strip():
        raise ValueError("baseline project_id must be a non-empty string")
    return project_id


def _render(text: str, kind: str, record_id: str, version: Optional[str], project_id: str, created_at: str) -> str:
    replacements = {
        "CHANGE_ME_PROJECT_ID": project_id,
        "1970-01-01T00:00:00Z": created_at,
        "CHANGE_ME_IR_ID": record_id if kind == "ir" else "CHANGE_ME_IR_ID",
        "CHANGE_ME_OBSERVATION_ID": record_id if kind == "observation" else "CHANGE_ME_OBSERVATION_ID",
        "CHANGE_ME_DISTINCTIVE_PRIMITIVE_ID": record_id if kind == "primitive" else "CHANGE_ME_DISTINCTIVE_PRIMITIVE_ID",
        "CHANGE_ME_DISTINCTIVE_RECIPE_ID": record_id if kind == "recipe" else "CHANGE_ME_DISTINCTIVE_RECIPE_ID",
        "CHANGE_ME_EXPERIENCE_ID": record_id if kind == "experience" else "CHANGE_ME_EXPERIENCE_ID",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    if kind == "primitive" and version is not None:
        text = text.replace('primitive_version: "0.1.0"', f'primitive_version: "{version}"')
    if kind == "recipe" and version is not None:
        text = text.replace('recipe_version: "0.1.0"', f'recipe_version: "{version}"')
    return text


def scaffold(
    workspace: Path,
    kind: str,
    record_id: str,
    version: Optional[str],
    created_at: str,
) -> list[str]:
    workspace = workspace.expanduser().resolve()
    if not workspace.is_dir():
        raise FileNotFoundError(f"workspace does not exist: {workspace}")
    specification = KINDS[kind]
    if specification.get("versioned") and version is None:
        raise ValueError(f"{kind} requires --version")
    if not specification.get("versioned") and version is not None:
        raise ValueError(f"{kind} does not accept --version")

    relative = specification["relative"].format(id=record_id, version=version)
    target = workspace / relative
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing path {target}")

    project_id = _project_id(workspace)
    missing = [name for name in specification["files"] if not (ASSET_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(f"skill assets are incomplete: {missing}")

    created_parent = not target.parent.exists()
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.record-", dir=str(target.parent)))
    created: list[str] = []
    installed = False
    try:
        for template_name, output_name in specification["files"].items():
            source = ASSET_DIR / template_name
            output = staging / output_name
            rendered = _render(
                source.read_text(encoding="utf-8"),
                kind,
                record_id,
                version,
                project_id,
                created_at,
            )
            output.write_text(rendered, encoding="utf-8", newline="\n")
            created.append((Path(relative) / output_name).as_posix())

        os.replace(staging, target)
        installed = True
        errors = validate_workspace(workspace)
        if errors:
            formatted = "\n".join(f"- {item}" for item in errors)
            raise RuntimeError(f"created record failed workspace validation:\n{formatted}")
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        if installed and target.exists():
            shutil.rmtree(target)
        if created_parent and target.parent.is_dir() and not any(target.parent.iterdir()):
            target.parent.rmdir()
        raise
    return sorted(created)


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("kind", choices=sorted(KINDS))
    parser.add_argument("record_id", type=_identifier)
    parser.add_argument("--version", type=_version)
    parser.add_argument("--created-at", type=_utc, default="1970-01-01T00:00:00Z")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    try:
        created = scaffold(
            args.workspace, args.kind, args.record_id, args.version, args.created_at
        )
    except (OSError, RuntimeError, ValueError) as exc:
        result = {"ok": False, "error": str(exc)}
        if args.json:
            print(json.dumps(result, indent=2, sort_keys=True))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    result = {"ok": True, "kind": args.kind, "record_id": args.record_id, "files": created}
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        for item in created:
            print(item)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
