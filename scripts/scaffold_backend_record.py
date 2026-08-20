#!/usr/bin/env python3
"""Create one backend lowering or tuning record without overwriting work."""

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

from validate_backend_workspace import validate_backend_workspace
from validate_search_graph import load_yaml_subset


SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_DIR = SCRIPT_DIR.parent
ASSET_DIR = SKILL_DIR / "assets"
ID_RE = re.compile(r"^[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*$")
VERSION_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:-[a-z0-9.-]+)?$")
UTC_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")

KINDS = {
    "target": {
        "relative": "backend/targets/{id}",
        "template": "backend-target-profile.template.yaml",
        "output": "target-profile.yaml",
    },
    "framework": {
        "relative": "backend/frameworks/{id}",
        "template": "backend-framework-contract.template.yaml",
        "output": "framework-contract.yaml",
    },
    "pattern": {
        "relative": "backend/patterns/{id}/{version}",
        "template": "backend-lowering-pattern.template.yaml",
        "output": "pattern.yaml",
        "versioned": True,
    },
    "capsule": {
        "relative": "backend/capsules/{id}/{version}",
        "template": "backend-kernel-capsule.template.yaml",
        "output": "capsule.yaml",
        "versioned": True,
    },
    "task": {
        "relative": "backend/tasks/{id}",
        "template": "backend-lowering-task.template.yaml",
        "output": "task.yaml",
    },
    "plan": {
        "relative": "backend/plans/{id}",
        "template": "backend-lowering-plan.template.yaml",
        "output": "plan.yaml",
    },
    "result": {
        "relative": "backend/results/{id}",
        "template": "backend-lowering-result.template.yaml",
        "output": "result.yaml",
    },
    "tuning-session": {
        "relative": "backend/tuning/{id}",
        "template": "backend-tuning-session.template.yaml",
        "output": "session.yaml",
    },
    "tuning-attempt": {
        "relative": "backend/tuning/{session_id}/attempts/{id}",
        "template": "backend-tuning-attempt.template.yaml",
        "output": "attempt.yaml",
        "requires_session": True,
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


def _render(
    text: str,
    kind: str,
    record_id: str,
    version: Optional[str],
    session_id: Optional[str],
    project_id: str,
    created_at: str,
) -> str:
    text = text.replace("CHANGE_ME_PROJECT_ID", project_id)
    text = text.replace("1970-01-01T00:00:00Z", created_at)
    id_replacements = {
        "target": ("CHANGE_ME_TARGET_PROFILE_ID", record_id),
        "framework": ("CHANGE_ME_FRAMEWORK_CONTRACT_ID", record_id),
        "pattern": ("CHANGE_ME_PATTERN_ID", record_id),
        "capsule": ("CHANGE_ME_CAPSULE_ID", record_id),
        "task": ("CHANGE_ME_TASK_ID", record_id),
        "plan": ("CHANGE_ME_PLAN_ID", record_id),
        "result": ("CHANGE_ME_RESULT_ID", record_id),
        "tuning-session": ("CHANGE_ME_SESSION_ID", record_id),
        "tuning-attempt": ("CHANGE_ME_ATTEMPT_ID", record_id),
    }
    old, new = id_replacements[kind]
    text = text.replace(old, new)
    if kind == "tuning-attempt" and session_id is not None:
        text = text.replace("CHANGE_ME_SESSION_ID", session_id)
    if kind == "pattern" and version is not None:
        text = text.replace('pattern_version: "0.1.0"', f'pattern_version: "{version}"')
    if kind == "capsule" and version is not None:
        text = text.replace('capsule_version: "0.1.0"', f'capsule_version: "{version}"')
    return text


def scaffold_backend_record(
    workspace: Path,
    kind: str,
    record_id: str,
    version: Optional[str],
    session_id: Optional[str],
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
    if specification.get("requires_session") and session_id is None:
        raise ValueError(f"{kind} requires --session-id")
    if not specification.get("requires_session") and session_id is not None:
        raise ValueError(f"{kind} does not accept --session-id")

    relative = specification["relative"].format(
        id=record_id, version=version, session_id=session_id
    )
    target = workspace / relative
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing path {target}")

    template = ASSET_DIR / specification["template"]
    if not template.is_file():
        raise FileNotFoundError(f"skill asset is missing: {template.name}")

    project_id = _project_id(workspace)
    created_parent = not target.parent.exists()
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.record-", dir=str(target.parent)))
    installed = False
    output_relative = (Path(relative) / specification["output"]).as_posix()
    try:
        rendered = _render(
            template.read_text(encoding="utf-8"),
            kind,
            record_id,
            version,
            session_id,
            project_id,
            created_at,
        )
        staging.joinpath(specification["output"]).write_text(
            rendered, encoding="utf-8", newline="\n"
        )
        os.replace(staging, target)
        installed = True
        errors = validate_backend_workspace(workspace)
        if errors:
            formatted = "\n".join(f"- {item}" for item in errors)
            raise RuntimeError(f"created backend record failed validation:\n{formatted}")
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        if installed and target.exists():
            shutil.rmtree(target)
        if created_parent and target.parent.is_dir() and not any(target.parent.iterdir()):
            target.parent.rmdir()
        raise
    return [output_relative]


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("kind", choices=sorted(KINDS))
    parser.add_argument("record_id", type=_identifier)
    parser.add_argument("--version", type=_version)
    parser.add_argument("--session-id", type=_identifier)
    parser.add_argument("--created-at", type=_utc, default="1970-01-01T00:00:00Z")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    try:
        created = scaffold_backend_record(
            args.workspace,
            args.kind,
            args.record_id,
            args.version,
            args.session_id,
            args.created_at,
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
