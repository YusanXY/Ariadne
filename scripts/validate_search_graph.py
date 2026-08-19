#!/usr/bin/env python3
"""Validate the lightweight YAML experiment record used by this skill.

This tool checks serialization safety and record integrity.  It deliberately
does not decide how many candidates to create, which phase to run, what counts
as correct, whether profiling is required, or whether a result is promotable.
Those choices belong to the user-defined project protocol.

Only the Python standard library is used.  The accepted YAML subset supports
two-space-indented mappings and sequences, ordinary scalars, and strict JSON
flow collections.  Anchors, aliases, tags, merge keys, block strings, tabs,
duplicate keys, and implicit YAML magic are rejected.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Optional


class YamlSubsetError(ValueError):
    """Raised when input is outside the deterministic YAML subset."""


@dataclass(frozen=True)
class _Line:
    number: int
    indent: int
    text: str


@dataclass(frozen=True)
class _StructuralScan:
    """Unquoted structural characters found on one logical YAML line."""

    comment_index: Optional[int]
    mapping_delimiters: tuple[int, ...]


_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_INT_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)$")
_FLOAT_RE = re.compile(
    r"^-?(?:(?:0|[1-9][0-9]*)\.[0-9]+|(?:0|[1-9][0-9]*)[eE][+-]?[0-9]+|"
    r"(?:0|[1-9][0-9]*)\.[0-9]+[eE][+-]?[0-9]+)$"
)


def _scan_structural(raw: str, line_number: int) -> _StructuralScan:
    """Scan quoting once for comments and block-mapping delimiters.

    This skill intentionally accepts a small YAML subset.  In block context a
    colon is a mapping delimiter only when it is followed by whitespace or the
    end of the line.  That keeps URI and digest scalars such as ``https://``
    and ``sha256:...`` intact.
    """
    quote: Optional[str] = None
    escaped = False
    flow_depth = 0
    mapping_delimiters: list[int] = []
    index = 0
    while index < len(raw):
        char = raw[index]
        if quote == '"':
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif quote == "'":
            if char == "'":
                if index + 1 < len(raw) and raw[index + 1] == "'":
                    index += 2
                    continue
                quote = None
        elif char in ("'", '"'):
            quote = char
        elif char in "[{":
            flow_depth += 1
        elif char in "]}" and flow_depth:
            flow_depth -= 1
        elif char == "#" and (index == 0 or raw[index - 1].isspace()):
            return _StructuralScan(index, tuple(mapping_delimiters))
        elif (
            char == ":"
            and flow_depth == 0
            and (index + 1 == len(raw) or raw[index + 1].isspace())
        ):
            mapping_delimiters.append(index)
        index += 1
    if quote is not None:
        raise YamlSubsetError(f"line {line_number}: unterminated quoted scalar")
    return _StructuralScan(None, tuple(mapping_delimiters))


def _without_comment(raw: str, line_number: int) -> str:
    scan = _scan_structural(raw, line_number)
    return raw if scan.comment_index is None else raw[: scan.comment_index]


def _split_mapping(text: str, line_number: int) -> tuple[str, str]:
    scan = _scan_structural(text, line_number)
    if scan.mapping_delimiters:
        index = scan.mapping_delimiters[0]
        key = text[:index].strip()
        if not _KEY_RE.fullmatch(key):
            raise YamlSubsetError(
                f"line {line_number}: mapping key {key!r} must match {_KEY_RE.pattern}"
            )
        return key, text[index + 1 :].strip()
    raise YamlSubsetError(f"line {line_number}: expected a mapping entry")


def _single_quoted_scalar(text: str, line_number: int) -> str:
    """Decode YAML single quotes without borrowing Python string semantics."""
    if len(text) < 2 or text[-1] != "'":
        raise YamlSubsetError(f"line {line_number}: invalid single-quoted string")
    inner = text[1:-1]
    result: list[str] = []
    index = 0
    while index < len(inner):
        char = inner[index]
        if char != "'":
            result.append(char)
            index += 1
            continue
        if index + 1 >= len(inner) or inner[index + 1] != "'":
            raise YamlSubsetError(
                f"line {line_number}: escape a single quote as two single quotes"
            )
        result.append("'")
        index += 2
    return "".join(result)


def _scalar(text: str, line_number: int) -> Any:
    if not text:
        raise YamlSubsetError(f"line {line_number}: use null for an empty value")
    if text == "null":
        return None
    if text == "true":
        return True
    if text == "false":
        return False
    if text == "~":
        raise YamlSubsetError(f"line {line_number}: use null instead of '~'")
    if text.startswith('"'):
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            raise YamlSubsetError(
                f"line {line_number}: invalid JSON-quoted string: {exc}"
            ) from exc
        if not isinstance(value, str):
            raise YamlSubsetError(f"line {line_number}: quoted scalar must be a string")
        return value
    if text.startswith("'"):
        return _single_quoted_scalar(text, line_number)
    if text.startswith(("[", "{")):
        def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"duplicate key {key!r}")
                result[key] = value
            return result

        try:
            value = json.loads(text, object_pairs_hook=reject_duplicates)
        except (json.JSONDecodeError, ValueError) as exc:
            raise YamlSubsetError(
                f"line {line_number}: flow collections must use strict JSON syntax: {exc}"
            ) from exc
        if not isinstance(value, (list, dict)):
            raise YamlSubsetError(f"line {line_number}: expected [] or {{}}")
        return value
    if text.startswith(("&", "*", "!", "|", ">", "`", "@")) or text == "---":
        raise YamlSubsetError(f"line {line_number}: unsupported or unsafe YAML feature")
    if _INT_RE.fullmatch(text):
        return int(text)
    if _FLOAT_RE.fullmatch(text):
        return float(text)
    return text


class _Parser:
    def __init__(self, lines: list[_Line]):
        self.lines = lines

    def parse(self) -> Any:
        if not self.lines:
            raise YamlSubsetError("document is empty")
        if self.lines[0].indent != 0:
            raise YamlSubsetError(
                f"line {self.lines[0].number}: document must start at column 1"
            )
        value, index = self._block(0, 0)
        if index != len(self.lines):
            raise YamlSubsetError(
                f"line {self.lines[index].number}: unexpected indentation"
            )
        return value

    def _block(self, index: int, indent: int) -> tuple[Any, int]:
        if index >= len(self.lines) or self.lines[index].indent != indent:
            line = self.lines[index] if index < len(self.lines) else self.lines[-1]
            raise YamlSubsetError(f"line {line.number}: invalid nested indentation")
        text = self.lines[index].text
        if text == "-" or text.startswith("- "):
            return self._sequence(index, indent)
        return self._mapping(index, indent)

    def _mapping(self, index: int, indent: int) -> tuple[dict[str, Any], int]:
        result: dict[str, Any] = {}
        while index < len(self.lines) and self.lines[index].indent == indent:
            line = self.lines[index]
            if line.text == "-" or line.text.startswith("- "):
                break
            key, raw_value = _split_mapping(line.text, line.number)
            if key in result:
                raise YamlSubsetError(f"line {line.number}: duplicate key {key!r}")
            index += 1
            if raw_value:
                result[key] = _scalar(raw_value, line.number)
            else:
                if index >= len(self.lines) or self.lines[index].indent != indent + 2:
                    raise YamlSubsetError(
                        f"line {line.number}: nested value must use two extra spaces"
                    )
                result[key], index = self._block(index, indent + 2)
            if index < len(self.lines) and self.lines[index].indent > indent:
                raise YamlSubsetError(
                    f"line {self.lines[index].number}: unexpected indentation after scalar"
                )
        return result, index

    def _mapping_tail(
        self, result: dict[str, Any], index: int, indent: int
    ) -> tuple[dict[str, Any], int]:
        while index < len(self.lines) and self.lines[index].indent == indent:
            line = self.lines[index]
            if line.text == "-" or line.text.startswith("- "):
                raise YamlSubsetError(
                    f"line {line.number}: expected a mapping key"
                )
            key, raw_value = _split_mapping(line.text, line.number)
            if key in result:
                raise YamlSubsetError(f"line {line.number}: duplicate key {key!r}")
            index += 1
            if raw_value:
                result[key] = _scalar(raw_value, line.number)
            else:
                if index >= len(self.lines) or self.lines[index].indent != indent + 2:
                    raise YamlSubsetError(
                        f"line {line.number}: nested value must use two extra spaces"
                    )
                result[key], index = self._block(index, indent + 2)
            if index < len(self.lines) and self.lines[index].indent > indent:
                raise YamlSubsetError(
                    f"line {self.lines[index].number}: unexpected indentation after scalar"
                )
        return result, index

    def _sequence(self, index: int, indent: int) -> tuple[list[Any], int]:
        result: list[Any] = []
        while index < len(self.lines) and self.lines[index].indent == indent:
            line = self.lines[index]
            if not (line.text == "-" or line.text.startswith("- ")):
                break
            item = line.text[1:].strip()
            index += 1
            if not item:
                if index >= len(self.lines) or self.lines[index].indent != indent + 2:
                    raise YamlSubsetError(
                        f"line {line.number}: empty sequence item has no value"
                    )
                value, index = self._block(index, indent + 2)
                result.append(value)
                continue
            try:
                key, raw_value = _split_mapping(item, line.number)
            except YamlSubsetError:
                value = _scalar(item, line.number)
                if index < len(self.lines) and self.lines[index].indent > indent:
                    raise YamlSubsetError(
                        f"line {self.lines[index].number}: scalar item cannot have children"
                    )
                result.append(value)
                continue
            mapping: dict[str, Any] = {}
            mapping_indent = indent + 2
            if raw_value:
                mapping[key] = _scalar(raw_value, line.number)
            else:
                if index >= len(self.lines) or self.lines[index].indent != mapping_indent + 2:
                    raise YamlSubsetError(
                        f"line {line.number}: inline mapping key has no nested value"
                    )
                mapping[key], index = self._block(index, mapping_indent + 2)
            if index < len(self.lines) and self.lines[index].indent == mapping_indent:
                mapping, index = self._mapping_tail(mapping, index, mapping_indent)
            if index < len(self.lines) and self.lines[index].indent > indent:
                raise YamlSubsetError(
                    f"line {self.lines[index].number}: unexpected indentation"
                )
            result.append(mapping)
        return result, index


def load_yaml_subset(path: Path) -> Any:
    lines: list[_Line] = []
    text = path.read_text(encoding="utf-8-sig")
    for number, raw in enumerate(text.splitlines(), 1):
        if "\t" in raw:
            raise YamlSubsetError(f"line {number}: tabs are prohibited")
        cleaned = _without_comment(raw, number).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        if indent % 2:
            raise YamlSubsetError(
                f"line {number}: indentation must be a multiple of two"
            )
        lines.append(_Line(number, indent, cleaned[indent:]))
    return _Parser(lines).parse()


def _safe_relative_path(value: str) -> Optional[str]:
    if not value:
        return "path is empty"
    if "\\" in value:
        return "use '/' rather than backslashes"
    if "\x00" in value or ":" in value:
        return "path contains an unsafe character"
    path = PurePosixPath(value)
    if path.is_absolute() or value.startswith("/"):
        return "absolute paths are not allowed"
    if any(part in ("", ".", "..") for part in path.parts):
        return "path must not contain '.', '..', or empty components"
    return None


def _check_one_path(
    value: Any,
    location: str,
    errors: list[str],
    workspace_root: Optional[Path],
    check_exists: bool,
) -> None:
    if value is None:
        return
    if not isinstance(value, str):
        errors.append(f"{location} must be a relative-path string or null")
        return
    problem = _safe_relative_path(value)
    if problem:
        errors.append(f"{location}: {problem}: {value!r}")
        return
    if workspace_root is not None and check_exists:
        target = workspace_root.joinpath(*PurePosixPath(value).parts)
        if not target.exists():
            errors.append(f"{location}: referenced path does not exist: {value!r}")


def _check_path_list(
    value: Any,
    location: str,
    errors: list[str],
    workspace_root: Optional[Path],
    check_exists: bool,
) -> None:
    """Check a path list declared by the core schema.

    Mapping entries are extensible artifact records. Only their explicit
    ``path`` member is interpreted as a path; every other member is free-form.
    """
    if value is None:
        return
    if not isinstance(value, list):
        errors.append(f"{location} must be a list or null")
        return
    for index, item in enumerate(value):
        item_location = f"{location}[{index}]"
        if isinstance(item, str) or item is None:
            _check_one_path(
                item, item_location, errors, workspace_root, check_exists
            )
        elif isinstance(item, dict):
            if "path" in item:
                _check_one_path(
                    item["path"],
                    f"{item_location}.path",
                    errors,
                    workspace_root,
                    check_exists,
                )
        else:
            errors.append(
                f"{item_location} must be a path string, artifact mapping, or null"
            )


def _string_id(value: Any, location: str, errors: list[str]) -> Optional[str]:
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{location} must be a non-empty string")
        return None
    return value


def _unique_optional_ints(
    records: list[Any], field: str, location: str, errors: list[str]
) -> None:
    seen: dict[int, int] = {}
    for index, record in enumerate(records):
        if not isinstance(record, dict) or field not in record:
            continue
        value = record[field]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            errors.append(f"{location}[{index}].{field} must be a non-negative integer")
            continue
        if value in seen:
            errors.append(
                f"{location}[{index}].{field} duplicates {location}[{seen[value]}].{field}"
            )
        else:
            seen[value] = index


def validate_graph(
    document: Any,
    workspace_root: Optional[Path] = None,
    check_paths_exist: bool = False,
) -> list[str]:
    """Return structural errors without imposing optimization policy."""
    errors: list[str] = []
    if not isinstance(document, dict):
        return ["document root must be a mapping"]

    root = workspace_root.expanduser().resolve() if workspace_root else None
    if check_paths_exist and root is None:
        errors.append("check_paths_exist requires workspace_root")

    if not isinstance(document.get("schema_version"), str):
        errors.append("schema_version must be a string")
    _string_id(document.get("project_id"), "project_id", errors)
    if "updated_at" in document and not isinstance(document["updated_at"], str):
        errors.append("updated_at must be a string when present")

    baseline = document.get("baseline")
    if not isinstance(baseline, dict):
        errors.append("baseline must be a mapping")
    else:
        if "config" in baseline:
            _check_one_path(
                baseline["config"], "$.baseline.config", errors, root, check_paths_exist
            )
        for field in ("manifest", "version_manifest"):
            if field in baseline:
                _check_one_path(
                    baseline[field],
                    f"$.baseline.{field}",
                    errors,
                    root,
                    check_paths_exist,
                )
        for field in ("results", "artifacts"):
            if field in baseline:
                _check_path_list(
                    baseline[field],
                    f"$.baseline.{field}",
                    errors,
                    root,
                    check_paths_exist,
                )

    stages = document.get("stages", [])
    if not isinstance(stages, list):
        errors.append("stages must be a list when present")
        stages = []
    stage_ids: set[str] = set()
    for index, stage in enumerate(stages):
        if not isinstance(stage, dict):
            errors.append(f"stages[{index}] must be a mapping")
            continue
        stage_id = _string_id(stage.get("id"), f"stages[{index}].id", errors)
        if stage_id is not None:
            if stage_id in stage_ids:
                errors.append(f"duplicate stage id: {stage_id!r}")
            stage_ids.add(stage_id)

    rounds = document.get("rounds")
    if not isinstance(rounds, list):
        errors.append("rounds must be a list")
        rounds = []
    _unique_optional_ints(rounds, "sequence", "rounds", errors)
    round_ids: set[str] = set()
    candidate_ids: set[str] = set()
    implementation_orders: dict[int, str] = {}
    for round_index, round_record in enumerate(rounds):
        round_location = f"rounds[{round_index}]"
        if not isinstance(round_record, dict):
            errors.append(f"{round_location} must be a mapping")
            continue
        round_id = _string_id(
            round_record.get("id"), f"{round_location}.id", errors
        )
        if round_id is not None:
            if round_id in round_ids:
                errors.append(f"duplicate round id: {round_id!r}")
            round_ids.add(round_id)

        candidates = round_record.get("candidates", [])
        if not isinstance(candidates, list):
            errors.append(f"{round_location}.candidates must be a list")
            continue
        for candidate_index, candidate in enumerate(candidates):
            candidate_location = (
                f"{round_location}.candidates[{candidate_index}]"
            )
            if not isinstance(candidate, dict):
                errors.append(f"{candidate_location} must be a mapping")
                continue
            candidate_id = _string_id(
                candidate.get("id"), f"{candidate_location}.id", errors
            )
            if candidate_id is not None:
                if candidate_id in candidate_ids:
                    errors.append(f"duplicate candidate id: {candidate_id!r}")
                candidate_ids.add(candidate_id)
            for field in ("record", "report"):
                if field in candidate:
                    _check_one_path(
                        candidate[field],
                        f"{candidate_location}.{field}",
                        errors,
                        root,
                        check_paths_exist,
                    )
            if "implementation_order" in candidate:
                order = candidate["implementation_order"]
                if isinstance(order, bool) or not isinstance(order, int) or order < 0:
                    errors.append(
                        f"{candidate_location}.implementation_order must be a non-negative integer"
                    )
                elif order in implementation_orders:
                    errors.append(
                        f"{candidate_location}.implementation_order duplicates "
                        f"candidate {implementation_orders[order]!r}"
                    )
                else:
                    implementation_orders[order] = candidate_id or candidate_location
            result = candidate.get("result")
            if isinstance(result, dict):
                if "artifacts" in result:
                    _check_path_list(
                        result["artifacts"],
                        f"{candidate_location}.result.artifacts",
                        errors,
                        root,
                        check_paths_exist,
                    )
                if "experience" in result:
                    _check_one_path(
                        result["experience"],
                        f"{candidate_location}.result.experience",
                        errors,
                        root,
                        check_paths_exist,
                    )
    return errors


def _records_by_id(records: Any) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    if not isinstance(records, list):
        return result
    for record in records:
        if isinstance(record, dict) and isinstance(record.get("id"), str):
            result[record["id"]] = record
    return result


def _history_prefix(
    previous: dict[str, Any], current: dict[str, Any], location: str, errors: list[str]
) -> None:
    old = previous.get("history")
    if old is None:
        return
    new = current.get("history")
    if not isinstance(old, list) or not isinstance(new, list):
        errors.append(f"{location}.history must remain a list")
    elif new[: len(old)] != old:
        errors.append(f"{location}.history must preserve its previous prefix")


def compare_append_only(previous: Any, current: Any) -> list[str]:
    """Optionally detect deleted records and rewritten explicit histories.

    Other fields may be edited freely; this is an audit aid, not a state machine.
    """
    errors: list[str] = []
    if not isinstance(previous, dict) or not isinstance(current, dict):
        return ["previous and current documents must both be mappings"]
    if previous.get("project_id") != current.get("project_id"):
        errors.append("project_id differs from the previous snapshot")

    old_rounds = _records_by_id(previous.get("rounds"))
    new_rounds = _records_by_id(current.get("rounds"))
    old_candidates: dict[str, dict[str, Any]] = {}
    new_candidates: dict[str, dict[str, Any]] = {}
    for record in old_rounds.values():
        old_candidates.update(_records_by_id(record.get("candidates")))
    for record in new_rounds.values():
        new_candidates.update(_records_by_id(record.get("candidates")))

    for round_id, old_round in old_rounds.items():
        new_round = new_rounds.get(round_id)
        if new_round is None:
            errors.append(f"previous round was removed: {round_id!r}")
        else:
            _history_prefix(old_round, new_round, f"round {round_id!r}", errors)
    for candidate_id, old_candidate in old_candidates.items():
        new_candidate = new_candidates.get(candidate_id)
        if new_candidate is None:
            errors.append(f"previous candidate was removed: {candidate_id!r}")
        else:
            _history_prefix(
                old_candidate,
                new_candidate,
                f"candidate {candidate_id!r}",
                errors,
            )
    return errors


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("--workspace-root", type=Path)
    parser.add_argument(
        "--check-paths-exist",
        action="store_true",
        help="Also require every recorded path to exist below --workspace-root",
    )
    parser.add_argument(
        "--previous",
        type=Path,
        help="Optionally check that prior record IDs and explicit history entries remain",
    )
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    try:
        current = load_yaml_subset(args.graph)
        errors = validate_graph(
            current,
            args.workspace_root,
            check_paths_exist=args.check_paths_exist,
        )
        if args.previous is not None:
            errors.extend(compare_append_only(load_yaml_subset(args.previous), current))
    except (OSError, YamlSubsetError) as exc:
        errors = [str(exc)]

    result = {"valid": not errors, "errors": errors, "graph": str(args.graph)}
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    elif errors:
        print("INVALID", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
    else:
        print("VALID")
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
