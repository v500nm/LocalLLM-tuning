"""Build and check the held-out + module-isolated evaluation set (Step 3)."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common import (
    disposable_clone,
    load_active_profile,
    load_jsonl,
    run_cmd,
    write_jsonl,
)
from scripts.guard import DEFAULT_CONFIG_PATH, load_sources, resolve_source_path

DEFAULT_EVAL_PATH = REPO_ROOT / "eval" / "tasks.jsonl"
DEFAULT_REVIEW_PATH = REPO_ROOT / "eval" / "REVIEW.md"
DEFAULT_TRAIN_TASKS_PATH = REPO_ROOT / "data" / "tasks.jsonl"
_TEST_MARKERS = ("test_", "_test.", ".test.", ".spec.", "/tests/", "/__tests__/", "tests/")


def _is_test_file(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").lower()
    return any(marker in norm for marker in _TEST_MARKERS) or norm.startswith("tests/")


def _module_of(rel_path: str) -> str:
    parts = [p for p in rel_path.replace("\\", "/").split("/") if p]
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}"
    return parts[0] if parts else "root"


def _verify_fail_before_pass_after(
    repo_dir: Path,
    parent_sha: str,
    fix_sha: str,
    test_files: list[str],
    verify_cmd: str,
) -> bool:
    """Confirm Verify fails on parent commit (with fix's tests) and passes on fix commit."""
    with tempfile.TemporaryDirectory() as tmp:
        clone_dir = disposable_clone(repo_dir, Path(tmp) / "eval_probe", commit=parent_sha)
        if test_files:
            code, _ = run_cmd(["git", "checkout", fix_sha, "--", *test_files], cwd=clone_dir)
            if code != 0:
                return False
        fail_code, _ = run_cmd(verify_cmd, cwd=clone_dir, shell=True, clean_env=True)
        if fail_code == 0:
            return False
        code, _ = run_cmd(["git", "checkout", "--force", fix_sha], cwd=clone_dir)
        if code != 0:
            return False
        pass_code, _ = run_cmd(verify_cmd, cwd=clone_dir, shell=True, clean_env=True)
        return pass_code == 0


def extract_tasks_from_repo(
    repo_path: Path,
    *,
    source_type: str,
    verify_cmd: str,
    limit: int,
    max_commits: int = 100,
) -> list[dict[str, Any]]:
    """Extract verified evaluation tasks from git commits in a disposable clone."""
    if not repo_path.exists():
        raise FileNotFoundError(f"Source repository not found: {repo_path}")

    tasks: list[dict[str, Any]] = []
    repo_name = repo_path.name
    code, log_out = run_cmd(
        ["git", "log", f"-n{max_commits}", "--pretty=format:%H\t%s"],
        cwd=repo_path,
    )
    if code != 0:
        return tasks

    for line in log_out.splitlines():
        if len(tasks) >= limit:
            break
        if "\t" not in line:
            continue
        fix_sha, subject = line.split("\t", 1)
        p_code, parent_out = run_cmd(["git", "rev-parse", f"{fix_sha}^"], cwd=repo_path)
        if p_code != 0:
            continue
        parent_sha = parent_out.strip()
        d_code, files_out = run_cmd(
            ["git", "diff-tree", "--no-commit-id", "--name-only", "-r", fix_sha],
            cwd=repo_path,
        )
        if d_code != 0:
            continue
        changed = [f.strip() for f in files_out.splitlines() if f.strip()]
        code_files = [f for f in changed if not _is_test_file(f)]
        test_files = [f for f in changed if _is_test_file(f)]
        if not code_files or len(code_files) > 5:
            continue
        if not _verify_fail_before_pass_after(repo_path, parent_sha, fix_sha, test_files, verify_cmd):
            continue

        task_idx = len(tasks) + 1
        modules = sorted({_module_of(f) for f in code_files})
        tasks.append(
            {
                "id": f"eval-{repo_name}-{task_idx:04d}",
                "repo": repo_name,
                "source_type": source_type,
                "source_path": str(repo_path),
                "modules": modules,
                "base_commit": parent_sha,
                "fix_commit": fix_sha,
                "type": "execute_step",
                "prompt": (
                    f"Implement this PLAN.md step in `{repo_name}`: {subject.strip()}\n"
                    f"Allowed files: {', '.join(code_files)}\n"
                    f"Verify: `{verify_cmd}`"
                ),
                "files_allowed": code_files,
                "test_files": test_files,
                "verify_command": verify_cmd,
            }
        )
    return tasks


def write_review_markdown(tasks: list[dict[str, Any]], review_path: Path) -> None:
    """Write eval/REVIEW.md summarizing extracted evaluation tasks for user approval."""
    review_path.parent.mkdir(parents=True, exist_ok=True)
    held_out_count = sum(1 for t in tasks if t.get("source_type") == "held_out")
    allowed_count = sum(1 for t in tasks if t.get("source_type") == "allowed_banned_module")
    lines = [
        "# Evaluation Set Review",
        "",
        f"- Total tasks: {len(tasks)}",
        f"- Held-out tasks: {held_out_count}",
        f"- Isolated allowed-module tasks: {allowed_count}",
        "",
        "| ID | Repo | Source | Modules | Verify |",
        "|---|---|---|---|---|",
    ]
    for task in tasks:
        mods = ", ".join(task.get("modules", []))
        lines.append(
            f"| {task['id']} | {task['repo']} | {task['source_type']} | {mods} | `{task['verify_command']}` |"
        )
    review_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def check_eval_set(
    eval_path: Path = DEFAULT_EVAL_PATH,
    train_tasks_path: Path = DEFAULT_TRAIN_TASKS_PATH,
    review_path: Path = DEFAULT_REVIEW_PATH,
    *,
    min_tasks: int | None = None,
) -> list[str]:
    """Validate eval/tasks.jsonl count, review file presence, and zero training overlap."""
    errors: list[str] = []
    if min_tasks is None:
        _, profile = load_active_profile(REPO_ROOT)
        min_tasks = int(profile["gates"]["eval_tasks"])

    if not eval_path.is_file():
        return [f"Missing evaluation file: {eval_path}"]
    tasks = load_jsonl(eval_path)
    if len(tasks) < min_tasks:
        errors.append(f"Expected at least {min_tasks} eval tasks, found {len(tasks)}")
    if not review_path.is_file():
        errors.append(f"Missing review file: {review_path}")

    eval_keys: set[tuple[str, str]] = set()
    eval_commits: set[tuple[str, str]] = set()
    for t in tasks:
        repo = str(t.get("repo", "")).lower()
        for mod in t.get("modules", []):
            eval_keys.add((repo, str(mod).lower()))
        if t.get("fix_commit"):
            eval_commits.add((repo, str(t["fix_commit"])))

    if train_tasks_path.is_file():
        for tr in load_jsonl(train_tasks_path):
            repo = str(tr.get("repo", "")).lower()
            for mod in tr.get("modules", []):
                if (repo, str(mod).lower()) in eval_keys:
                    errors.append(f"Overlap between eval and train module: {repo}/{mod}")
            if tr.get("fix_commit") and (repo, str(tr["fix_commit"])) in eval_commits:
                errors.append(f"Overlap between eval and train commit: {repo}@{tr['fix_commit']}")
    return errors


def build_eval_set(
    config_path: Path = DEFAULT_CONFIG_PATH,
    eval_path: Path = DEFAULT_EVAL_PATH,
    review_path: Path = DEFAULT_REVIEW_PATH,
) -> list[dict[str, Any]]:
    """Build eval/tasks.jsonl and eval/REVIEW.md from held_out and isolated allowed modules."""
    _, profile = load_active_profile(REPO_ROOT)
    target_count = int(profile["gates"]["eval_tasks"])
    sources = load_sources(config_path)

    held_out_entries = sources.get("held_out", [])
    allowed_entries = sources.get("allowed", [])
    if not held_out_entries and not allowed_entries:
        raise ValueError("No held_out or allowed sources configured")

    held_target = round(target_count * 2 / 3)
    allowed_target = target_count - held_target
    tasks: list[dict[str, Any]] = []

    for entry in held_out_entries:
        if len(tasks) >= held_target:
            break
        repo_path = Path(str(resolve_source_path(entry["path"])))
        tasks.extend(
            extract_tasks_from_repo(
                repo_path,
                source_type="held_out",
                verify_cmd=entry.get("test", "pytest"),
                limit=held_target - len(tasks),
            )
        )

    for entry in allowed_entries:
        if len(tasks) >= target_count:
            break
        repo_path = Path(str(resolve_source_path(entry["path"])))
        remaining = min(allowed_target, target_count - len(tasks))
        tasks.extend(
            extract_tasks_from_repo(
                repo_path,
                source_type="allowed_banned_module",
                verify_cmd=entry.get("test", "pytest"),
                limit=remaining,
            )
        )

    write_jsonl(eval_path, tasks)
    write_review_markdown(tasks, review_path)
    return tasks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or check evaluation tasks.")
    parser.add_argument("--check", action="store_true", help="Verify eval/tasks.jsonl and overlap")
    parser.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument("--review-path", type=Path, default=DEFAULT_REVIEW_PATH)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args(argv)

    if args.check:
        errors = check_eval_set(args.eval_path, review_path=args.review_path)
        if errors:
            for err in errors:
                print(f"FAIL: {err}")
            return 1
        print(f"PASS: eval set verified at {args.eval_path}")
        return 0

    try:
        tasks = build_eval_set(args.config, args.eval_path, args.review_path)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"BLOCKED: {exc}")
        return 2
    print(f"Generated {len(tasks)} evaluation task(s) -> {args.eval_path}")
    errors = check_eval_set(args.eval_path, review_path=args.review_path)
    for err in errors:
        print(f"WARN: {err}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
