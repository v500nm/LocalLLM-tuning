"""Row schema and reject-rule validator for training JSONL files."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common import load_active_profile as _load_profile_pair
from scripts.guard import DEFAULT_CONFIG_PATH, repo_names_in_section
from scripts.scrub import row_has_secret

REQUIRED_FIELDS = (
    "id",
    "repo",
    "base_commit",
    "type",
    "generator",
    "tools",
    "messages",
    "verify",
    "files_allowed",
    "files_changed",
)
VALID_ROW_TYPES = {
    "execute_step",
    "recover_check",
    "report_blocked",
    "resume_handoff",
    "status_handoff",
}
VALID_ROLES = {"system", "user", "assistant", "tool"}

_PROPRIETARY_GENERATOR_RE = re.compile(
    r"(?i)(?:^|[/:-])(?:claude|gemini|gpt|o1|o3|o4|anthropic|openai|google|unknown)(?:$|[/:-])"
)
_TEST_FILE_RE = re.compile(
    r"(?i)(?:^|/)(?:tests?|__tests__)/|(?:^|/)test_[^/]+$|\.(?:test|spec)\.[^./]+$|_test\.[^./]+$"
)
_SKIP_TEST_RE = re.compile(
    r"(?:\.(?:skip|only)\s*\(|\bx(?:it|describe|test)\s*\(|@unittest\.skip|@pytest\.mark\.skip|"
    r"\bpytest\.skip\s*\(|\bt\.Skip\s*\(|\bskipIf\s*\()"
)
_TAUTOLOGY_ASSERT_RE = re.compile(
    r"(?i)(?:\bexpect\s*\(\s*true\s*\)\s*\.toBe\s*\(\s*true\s*\)|\bassert\s+True\b|"
    r"\bassertEqual\s*\(\s*1\s*,\s*1\s*\)|\bassertTrue\s*\(\s*True\s*\))"
)
_COMMENTED_ASSERT_RE = re.compile(r"(?m)^\s*(?://|#)\s*(?:assert|expect\s*\(|self\.assert)")
_ASSERTION_TOKEN_RE = re.compile(r"\b(?:assert\w*|expect)\b")
_WEAK_MATCHER_RE = re.compile(r"\.(?:toBeDefined|toBeTruthy)\s*\(")
_PASS_CLAIM_RE = re.compile(
    r"(?i)\b(?:verify\s+(?:passed|succeeded)|all\s+tests\s+pass(?:ed)?|"
    r"tests\s+pass(?:ed)?|exited\s+0|exit\s+code\s+0|step\s+complete|done)\b"
)
_FILE_EDIT_TOOL_NAMES = {"edit", "edit_file", "write", "write_file", "patch", "apply_patch"}


class RowValidationError(ValueError):
    """Raised when a training row fails validation."""


def load_active_profile(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Load the active model profile JSON via config/active.json."""
    _, profile = _load_profile_pair(repo_root)
    return profile


def _norm_rel_path(raw: str) -> str:
    cleaned = raw.replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def _is_test_path(path: str) -> bool:
    return bool(_TEST_FILE_RE.search(_norm_rel_path(path)))


def _parse_tool_args(tool_call: dict[str, Any]) -> dict[str, Any]:
    fn = tool_call.get("function") if isinstance(tool_call.get("function"), dict) else tool_call
    args = fn.get("arguments", tool_call.get("input", {}))
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
            return parsed if isinstance(parsed, dict) else {"raw": args}
        except json.JSONDecodeError:
            return {"raw": args}
    return args if isinstance(args, dict) else {}


def _tool_name(tool_call: dict[str, Any]) -> str:
    fn = tool_call.get("function") if isinstance(tool_call.get("function"), dict) else tool_call
    return str(fn.get("name", "")).lower()


def _check_generator(
    generator: Any,
    allowed_generators: set[str],
    errors: list[str],
) -> None:
    if not isinstance(generator, str) or not generator.strip():
        errors.append("missing or empty generator")
        return
    if generator.startswith("auto/"):
        errors.append(f"router generator not allowed: {generator}")
        return
    if _PROPRIETARY_GENERATOR_RE.search(generator):
        errors.append(f"disallowed or unknown generator: {generator}")
        return
    if generator not in allowed_generators:
        errors.append(f"unknown generator '{generator}' (expected one of {sorted(allowed_generators)})")


def _check_repo(
    repo: Any,
    config_path: Path,
    errors: list[str],
) -> None:
    if not isinstance(repo, str) or not repo.strip():
        errors.append("missing or empty repo")
        return
    repo_l = repo.strip().lower()
    if not config_path.is_file():
        return
    for section in ("held_out", "excluded", "not_ready"):
        if repo_l in repo_names_in_section(section, config_path):
            errors.append(f"repo '{repo}' is in {section} sources")
            return
    allowed = repo_names_in_section("allowed", config_path)
    if allowed and repo_l not in allowed:
        errors.append(f"repo '{repo}' is not in allowed sources")


def _check_messages_and_tools(
    row: dict[str, Any],
    files_allowed: set[str],
    errors: list[str],
) -> None:
    messages = row["messages"]
    if not isinstance(messages, list) or not messages:
        errors.append("messages must be a non-empty list")
        return

    has_trainable_assistant = False
    verify_cmd = " ".join(str(row["verify"].get("command", "")).split())
    verify_ran = False
    verify_call_ids: set[str] = set()
    verify_tool_returned = False

    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            errors.append(f"message[{idx}] must be an object")
            continue
        role = msg.get("role")
        if role not in VALID_ROLES:
            errors.append(f"message[{idx}] has invalid role {role!r}")
            continue

        train_flag = msg.get("train")
        if train_flag is not None and not isinstance(train_flag, bool):
            errors.append(f"message[{idx}].train must be boolean")

        if role in {"system", "user", "tool"} and train_flag is True:
            errors.append(f"message[{idx}] with role '{role}' cannot have train=true")

        if role == "tool" and msg.get("tool_call_id") in verify_call_ids:
            verify_tool_returned = True

        if role != "assistant":
            continue

        if train_flag is True:
            has_trainable_assistant = True

        tool_calls = msg.get("tool_calls") or []
        if not isinstance(tool_calls, list):
            errors.append(f"message[{idx}].tool_calls must be a list")
            continue

        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            name = _tool_name(tc)
            args = _parse_tool_args(tc)
            args_text = json.dumps(args, ensure_ascii=False)

            if name in _FILE_EDIT_TOOL_NAMES:
                target = args.get("path") or args.get("file_path") or args.get("target_file")
                if isinstance(target, str):
                    norm_target = _norm_rel_path(target)
                    if norm_target not in files_allowed:
                        errors.append(f"tool call touches unlisted file '{norm_target}'")
                    if _is_test_path(norm_target):
                        errors.append(f"tool call edits test file '{norm_target}'")

            if _SKIP_TEST_RE.search(args_text):
                errors.append("tool call skips tests")

            new_text = str(
                args.get("newString", args.get("new_string", args.get("content", args.get("patch", ""))))
            )
            old_text = str(args.get("oldString", args.get("old_string", "")))
            if _TAUTOLOGY_ASSERT_RE.search(new_text) or _COMMENTED_ASSERT_RE.search(new_text):
                errors.append("tool call weakens assertions")
            elif old_text:
                old_count = len(_ASSERTION_TOKEN_RE.findall(old_text))
                new_count = len(_ASSERTION_TOKEN_RE.findall(new_text))
                if old_count > 0 and (new_count < old_count or _WEAK_MATCHER_RE.search(new_text)):
                    errors.append("tool call weakens assertions")

            cmd = str(args.get("command", args.get("cmd", "")))
            norm_cmd = " ".join(cmd.split())
            if verify_cmd and verify_cmd in norm_cmd:
                verify_ran = True
                if tc.get("id"):
                    verify_call_ids.add(str(tc["id"]))
                else:
                    verify_tool_returned = True

        content = str(msg.get("content") or "")
        if _PASS_CLAIM_RE.search(content) and not (verify_ran and verify_tool_returned):
            errors.append("claims a pass without running Verify")

    if not has_trainable_assistant:
        errors.append("row has no assistant turn with train=true")

    if row["type"] in {"execute_step", "recover_check"} and not (verify_ran and verify_tool_returned):
        if "claims a pass without running Verify" not in errors:
            errors.append("claims a pass without running Verify")


def validate_row(
    row: dict[str, Any],
    *,
    allowed_generators: set[str] | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    repo_root: Path = REPO_ROOT,
) -> list[str]:
    """Validate one training row and return a list of failure reasons (empty if valid)."""
    errors: list[str] = []
    if not isinstance(row, dict):
        return ["row must be a JSON object"]

    for field in REQUIRED_FIELDS:
        if field not in row:
            errors.append(f"missing required field '{field}'")
    if errors:
        return errors

    if row["type"] not in VALID_ROW_TYPES:
        errors.append(f"invalid type {row['type']!r}")

    for list_field in ("tools", "files_allowed", "files_changed"):
        if not isinstance(row[list_field], list):
            errors.append(f"'{list_field}' must be a list")

    verify = row["verify"]
    if not isinstance(verify, dict) or not isinstance(verify.get("command"), str) or not verify["command"].strip():
        errors.append("verify.command must be a non-empty string")
    elif isinstance(verify.get("exit_code"), bool) or not isinstance(verify.get("exit_code"), int):
        errors.append("verify.exit_code must be an integer")
    elif row["type"] in {"execute_step", "recover_check"} and verify["exit_code"] != 0:
        errors.append(f"verify.exit_code must be 0 for {row['type']}")

    if allowed_generators is None:
        profile = load_active_profile(repo_root)
        allowed_generators = {profile["model"]["hf_id"]}

    _check_generator(row["generator"], allowed_generators, errors)
    _check_repo(row["repo"], config_path, errors)

    secrets = row_has_secret(row)
    if secrets:
        errors.append(f"contains secret: {', '.join(secrets)}")

    if isinstance(row["files_allowed"], list) and isinstance(row["files_changed"], list):
        allowed_set = {_norm_rel_path(str(p)) for p in row["files_allowed"]}
        changed_list = [_norm_rel_path(str(p)) for p in row["files_changed"]]
        for path in changed_list:
            if _is_test_path(path):
                errors.append(f"edits test file '{path}'")
            if path not in allowed_set:
                errors.append(f"touches unlisted file '{path}'")
        if row["type"] == "report_blocked" and changed_list:
            errors.append("report_blocked row must not change files")
    else:
        allowed_set = set()

    if not any("verify." in e for e in errors):
        _check_messages_and_tools(row, allowed_set, errors)

    return errors


def validate_jsonl_file(
    jsonl_path: str | os.PathLike[str],
    *,
    allowed_generators: set[str] | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    repo_root: Path = REPO_ROOT,
) -> tuple[int, list[tuple[int, str, list[str]]]]:
    """Validate every row in a JSONL file; return (total_rows, failures)."""
    path = Path(jsonl_path)
    failures: list[tuple[int, str, list[str]]] = []
    total = 0
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            total += 1
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                failures.append((line_no, "<invalid-json>", [str(exc)]))
                continue
            row_id = str(row.get("id", "<no-id>")) if isinstance(row, dict) else "<non-dict>"
            errs = validate_row(
                row,
                allowed_generators=allowed_generators,
                config_path=config_path,
                repo_root=repo_root,
            )
            if errs:
                failures.append((line_no, row_id, errs))
    if total == 0:
        failures.append((0, "<empty>", ["JSONL file contains no rows"]))
    return total, failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate training JSONL rows.")
    parser.add_argument("jsonl_path", help="Path to JSONL file to validate")
    args = parser.parse_args(argv)

    total, failures = validate_jsonl_file(args.jsonl_path)
    passed = total - len(failures)
    print(f"Validated {total} row(s): {passed} passed, {len(failures)} failed")
    for line_no, row_id, errs in failures:
        print(f"  line {line_no} ({row_id}): {'; '.join(errs)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
