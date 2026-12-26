"""Generate and validate training tasks in disposable clones (Step 5)."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import tempfile
from collections import Counter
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
from scripts.guard import DEFAULT_CONFIG_PATH, check_path, load_sources, repo_names_in_section

DEFAULT_TASKS_PATH = REPO_ROOT / "data" / "tasks.jsonl"
DEFAULT_EVAL_PATH = REPO_ROOT / "eval" / "tasks.jsonl"
_TEST_MARKERS = ("test_", "_test.", ".test.", ".spec.", "/tests/", "/__tests__/", "tests/")
_BUG_MUTATIONS = [
    (" == ", " != "),
    (" != ", " == "),
    (" + ", " - "),
    (" >= ", " > "),
    (" <= ", " < "),
    ("return True", "return False"),
    ("return False", "return True"),
]


def _is_test_file(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").lower()
    return any(m in norm for m in _TEST_MARKERS) or norm.startswith("tests/")


def _module_of(rel_path: str) -> str:
    parts = [p for p in rel_path.replace("\\", "/").split("/") if p]
    return f"{parts[0]}/{parts[1]}" if len(parts) >= 2 else (parts[0] if parts else "root")


def _find_matching_test(rel_path: str, test_files: list[str]) -> str | None:
    stem = Path(rel_path).stem.lower()
    if len(stem) < 3:
        return None
    for tf in test_files:
        t_stem = Path(tf).stem.lower().replace(".test", "").replace(".spec", "").replace("_test", "")
        if t_stem == stem or t_stem == f"test_{stem}":
            return tf
    return None


def _scoped_verify(base_verify: str, matched_test: str | None) -> str:
    if matched_test and "vitest run" in base_verify and matched_test not in base_verify:
        return f"{base_verify} {matched_test}"
    return base_verify


def _signature(text: str) -> str:
    normalized = " ".join(re.findall(r"[A-Za-z0-9_]+", text.lower()))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _verify_broken_then_restored(
    clone_dir: Path,
    verify_cmd: str,
    mutate_fn: Any,
) -> bool:
    """Confirm verify fails when mutated/broken and passes when restored via git."""
    if not mutate_fn(clone_dir):
        return False
    broken_code, _ = run_cmd(verify_cmd, cwd=clone_dir, shell=True, clean_env=True)
    run_cmd(["git", "checkout", "--", "."], cwd=clone_dir)
    if broken_code == 0:
        return False
    ok_code, _ = run_cmd(verify_cmd, cwd=clone_dir, shell=True, clean_env=True)
    return ok_code == 0


def generate_tasks_for_repo(
    repo_path: Path,
    *,
    verify_cmd: str,
    banned_modules: set[tuple[str, str]],
    seen_signatures: set[str],
    config_path: Path = DEFAULT_CONFIG_PATH,
    max_tasks: int = 150,
) -> list[dict[str, Any]]:
    """Create verified training tasks from commit replay and bug injection in disposable clones."""
    check_path(repo_path, config_path=config_path)
    if not repo_path.exists():
        raise FileNotFoundError(f"Allowed repository not found: {repo_path}")

    repo_name = repo_path.name
    tasks: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp:
        ws = disposable_clone(repo_path, Path(tmp) / "work")
        code, head_out = run_cmd(["git", "rev-parse", "HEAD"], cwd=ws)
        if code != 0:
            return tasks
        head_sha = head_out.strip()

        # Strategy 1: Commit replay (commits that include tests and code)
        _, log_out = run_cmd(["git", "log", "-n80", "--pretty=format:%H\t%s"], cwd=ws)
        for line in log_out.splitlines():
            if len(tasks) >= max_tasks or "\t" not in line:
                break
            fix_sha, subject = line.split("\t", 1)
            p_code, p_out = run_cmd(["git", "rev-parse", f"{fix_sha}^"], cwd=ws)
            if p_code != 0:
                continue
            parent_sha = p_out.strip()
            _, files_out = run_cmd(
                ["git", "diff-tree", "--no-commit-id", "--name-only", "-r", fix_sha],
                cwd=ws,
            )
            changed = [f.strip() for f in files_out.splitlines() if f.strip()]
            code_files = [f for f in changed if not _is_test_file(f)]
            test_files = [f for f in changed if _is_test_file(f)]
            if not code_files or not test_files or len(code_files) > 5:
                continue
            modules = sorted({_module_of(f) for f in code_files})
            if any((repo_name.lower(), m.lower()) in banned_modules for m in modules):
                continue

            sig = _signature(f"{subject}|{'|'.join(sorted(code_files))}")
            if sig in seen_signatures:
                continue

            run_cmd(["git", "checkout", "--force", parent_sha], cwd=ws)
            run_cmd(["git", "checkout", fix_sha, "--", *test_files], cwd=ws)
            fail_code, _ = run_cmd(verify_cmd, cwd=ws, shell=True, clean_env=True)
            run_cmd(["git", "checkout", "--force", fix_sha], cwd=ws)
            pass_code, _ = run_cmd(verify_cmd, cwd=ws, shell=True, clean_env=True)
            if fail_code == 0 or pass_code != 0:
                continue

            seen_signatures.add(sig)
            tasks.append(
                {
                    "id": f"train-{repo_name}-{len(tasks) + 1:04d}",
                    "repo": repo_name,
                    "source_path": str(repo_path),
                    "strategy": "commit_replay",
                    "modules": modules,
                    "base_commit": parent_sha,
                    "fix_commit": fix_sha,
                    "signature": sig,
                    "type": "execute_step",
                    "prompt": (
                        f"Complete this PLAN.md step in `{repo_name}`: {subject.strip()}\n"
                        f"Files allowed: {', '.join(code_files)}\n"
                        f"Verify: `{verify_cmd}`"
                    ),
                    "files_allowed": code_files,
                    "test_files": test_files,
                    "verify_command": verify_cmd,
                }
            )

        # Strategy 2: Small bug injection at HEAD on tested non-test source files
        run_cmd(["git", "checkout", "--force", head_sha], cwd=ws)
        _, ls_out = run_cmd(["git", "ls-files"], cwd=ws)
        tracked = [f.strip() for f in ls_out.splitlines() if f.strip()]
        repo_tests = [f for f in tracked if _is_test_file(f) and ".spec." not in f.lower() and "/e2e/" not in f.lower()]
        code_candidates = [
            f for f in tracked
            if not _is_test_file(f) and f.endswith((".py", ".ts", ".tsx", ".js", ".go"))
        ]
        # Probe files with a matching unit test first for speed and clean per-file verify commands.
        matched_pairs = [(f, _find_matching_test(f, repo_tests)) for f in code_candidates]
        matched_pairs.sort(key=lambda pair: 0 if pair[1] else 1)
        for rel, matched_test in matched_pairs:
            if len(tasks) >= max_tasks:
                break
            mod = _module_of(rel)
            if (repo_name.lower(), mod.lower()) in banned_modules:
                continue
            target = ws / rel
            if not target.is_file():
                continue
            scoped_cmd = _scoped_verify(verify_cmd, matched_test)
            original = target.read_text(encoding="utf-8", errors="replace")
            for old_op, new_op in _BUG_MUTATIONS:
                if old_op not in original:
                    continue
                mutated = original.replace(old_op, new_op, 1)
                sig = _signature(f"bug|{rel}|{old_op}->{new_op}")
                if sig in seen_signatures:
                    continue

                def _apply_bug(clone: Path, fpath: str = rel, body: str = mutated) -> bool:
                    (clone / fpath).write_text(body, encoding="utf-8")
                    return True

                if _verify_broken_then_restored(ws, scoped_cmd, _apply_bug):
                    seen_signatures.add(sig)
                    tasks.append(
                        {
                            "id": f"train-{repo_name}-{len(tasks) + 1:04d}",
                            "repo": repo_name,
                            "source_path": str(repo_path),
                            "strategy": "bug_injection",
                            "modules": [mod],
                            "base_commit": head_sha,
                            "mutated_files": {rel: mutated},
                            "signature": sig,
                            "type": "execute_step",
                            "prompt": (
                                f"Fix the failing behaviour in `{rel}` in `{repo_name}`.\n"
                                f"Files allowed: {rel}\n"
                                f"Verify: `{scoped_cmd}`"
                            ),
                            "files_allowed": [rel],
                            "verify_command": scoped_cmd,
                        }
                    )
                    break
    return tasks


def build_training_tasks(
    config_path: Path = DEFAULT_CONFIG_PATH,
    eval_path: Path = DEFAULT_EVAL_PATH,
    output_path: Path = DEFAULT_TASKS_PATH,
) -> list[dict[str, Any]]:
    """Build deduplicated training tasks across all allowed repos, capping any repo at 35%."""
    _, profile = load_active_profile(REPO_ROOT)
    min_tasks = int(profile["gates"]["min_training_tasks"])
    sources = load_sources(config_path)
    allowed = sources.get("allowed", [])

    banned_modules: set[tuple[str, str]] = set()
    for ev in load_jsonl(eval_path):
        repo_l = str(ev.get("repo", "")).lower()
        for mod in ev.get("modules", []):
            banned_modules.add((repo_l, str(mod).lower()))

    seen_signatures: set[str] = set()
    per_repo_cap = max(1, int(min_tasks * 0.35))
    all_tasks: list[dict[str, Any]] = []
    for entry in allowed:
        repo_path = Path(str(check_path(entry["path"], config_path=config_path)))
        all_tasks.extend(
            generate_tasks_for_repo(
                repo_path,
                verify_cmd=entry.get("test", "pytest"),
                banned_modules=banned_modules,
                seen_signatures=seen_signatures,
                config_path=config_path,
                max_tasks=per_repo_cap,
            )
        )
    write_jsonl(output_path, all_tasks)
    return all_tasks


def check_training_tasks(
    tasks_path: Path = DEFAULT_TASKS_PATH,
    eval_path: Path = DEFAULT_EVAL_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
    *,
    min_tasks: int | None = None,
) -> list[str]:
    """Validate task count, zero held-out/eval overlap, 35% repo cap, and uniqueness."""
    errors: list[str] = []
    if min_tasks is None:
        _, profile = load_active_profile(REPO_ROOT)
        min_tasks = int(profile["gates"]["min_training_tasks"])

    if not tasks_path.is_file():
        return [f"Missing training tasks file: {tasks_path}"]
    tasks = load_jsonl(tasks_path)
    if len(tasks) < min_tasks:
        errors.append(f"Expected at least {min_tasks} training tasks, found {len(tasks)}")

    held_out = repo_names_in_section("held_out", config_path) if config_path.is_file() else set()
    excluded = repo_names_in_section("excluded", config_path) if config_path.is_file() else set()
    eval_modules: set[tuple[str, str]] = set()
    for ev in load_jsonl(eval_path):
        for mod in ev.get("modules", []):
            eval_modules.add((str(ev.get("repo", "")).lower(), str(mod).lower()))

    repo_counts: Counter[str] = Counter()
    seen_sigs: set[str] = set()
    for t in tasks:
        repo = str(t.get("repo", ""))
        repo_l = repo.lower()
        repo_counts[repo] += 1
        if repo_l in held_out or repo_l in excluded:
            errors.append(f"Task {t.get('id')} comes from blocked repo '{repo}'")
        for mod in t.get("modules", []):
            if (repo_l, str(mod).lower()) in eval_modules:
                errors.append(f"Task {t.get('id')} overlaps banned eval module {repo}/{mod}")
        sig = t.get("signature") or _signature(str(t.get("prompt", "")))
        if sig in seen_sigs:
            errors.append(f"Near-duplicate task detected: {t.get('id')}")
        seen_sigs.add(sig)

    if tasks and len(repo_counts) >= 3:
        for repo, count in repo_counts.items():
            if count / len(tasks) > 0.35:
                errors.append(f"Repo '{repo}' exceeds 35% cap ({count}/{len(tasks)})")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or check training tasks.")
    parser.add_argument("--check", action="store_true", help="Validate data/tasks.jsonl")
    parser.add_argument("--tasks-path", type=Path, default=DEFAULT_TASKS_PATH)
    parser.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args(argv)

    if args.check:
        errors = check_training_tasks(args.tasks_path, args.eval_path, args.config)
        if errors:
            for err in errors:
                print(f"FAIL: {err}")
            return 1
        print(f"PASS: training tasks verified at {args.tasks_path}")
        return 0

    try:
        tasks = build_training_tasks(args.config, args.eval_path, args.tasks_path)
    except (FileNotFoundError, PermissionError, ValueError, RuntimeError) as exc:
        print(f"BLOCKED: {exc}")
        return 2
    print(f"Generated {len(tasks)} training task(s) -> {args.tasks_path}")
    errors = check_training_tasks(args.tasks_path, args.eval_path, args.config)
    for err in errors:
        print(f"WARN: {err}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
