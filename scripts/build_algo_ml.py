"""Build the algorithm/ML evaluation repo and tasks from eval/algo_ml/specs.py (Phase C).

Writes runs/algo_ml_repo (a git repo whose modules are stubs) and eval/tasks_algo_ml.jsonl.
Every task is checked: its test must fail on the stub and pass on the reference solution.
These tasks were written by Claude, so they are evaluation-only and never training data.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.algo_ml.specs import SPECS
from scripts.common import run_cmd, write_jsonl
from scripts.harness import run_in_workspace

DEFAULT_REPO = REPO_ROOT / "runs" / "algo_ml_repo"
DEFAULT_TASKS = REPO_ROOT / "eval" / "tasks_algo_ml.jsonl"
RULES = "# Repo rules\n- Python 3 standard library only; no new dependencies.\n- Never edit files under tests/.\n"


def module_path(spec: dict) -> str:
    match = re.search(r"^from ((?:algo|ml)\.\w+) import", spec["test"], re.MULTILINE)
    if not match:
        raise ValueError(f"{spec['id']}: cannot find module import in test")
    return match.group(1).replace(".", "/") + ".py"


def verify_command(spec: dict) -> str:
    return f"python3 -m unittest tests.test_{spec['id']}"


def write_tree(root: Path, solution: str) -> None:
    """solution: 'stub' or 'ref'."""
    for pkg in ("algo", "ml", "tests"):
        (root / pkg).mkdir(parents=True, exist_ok=True)
        (root / pkg / "__init__.py").write_text("", encoding="utf-8")
    (root / "AGENTS.md").write_text(RULES, encoding="utf-8")
    for spec in SPECS:
        (root / module_path(spec)).write_text(spec[solution], encoding="utf-8")
        (root / "tests" / f"test_{spec['id']}.py").write_text(spec["test"], encoding="utf-8")


def check_specs() -> list[str]:
    errors = []
    with tempfile.TemporaryDirectory() as tmp:
        for solution, want_pass in (("stub", False), ("ref", True)):
            root = Path(tmp) / solution
            write_tree(root, solution)
            for spec in SPECS:
                code, out = run_in_workspace(root, verify_command(spec), timeout_sec=60)
                if (code == 0) != want_pass:
                    errors.append(f"{spec['id']}: tests {'fail' if want_pass else 'pass'} on {solution}\n{out[-800:]}")
    return errors


def build(repo: Path, tasks_path: Path) -> list[dict]:
    if repo.exists():
        shutil.rmtree(repo)
    repo.mkdir(parents=True)
    write_tree(repo, "stub")
    run_cmd(["git", "init", "-q", "-b", "main"], cwd=repo)
    run_cmd(["git", "add", "-A"], cwd=repo)
    run_cmd(["git", "-c", "user.email=eval@local", "-c", "user.name=Eval", "commit", "-qm", "stubs"], cwd=repo)
    _, sha = run_cmd(["git", "rev-parse", "HEAD"], cwd=repo)
    tasks = []
    for spec in SPECS:
        path = module_path(spec)
        cmd = verify_command(spec)
        tasks.append({
            "id": f"algoml-{spec['id']}",
            "repo": "algo_ml",
            "category": spec["category"],
            "source_type": "claude_authored_eval_only",
            "source_path": str(repo),
            "base_commit": sha.strip(),
            "type": "execute_step",
            "files_allowed": [path],
            "test_files": [f"tests/test_{spec['id']}.py"],
            "verify_command": cmd,
            "prompt": f"Complete this PLAN.md step in `algo_ml`: {spec['prompt']}\nFiles allowed: {path}\nVerify: `{cmd}`",
        })
    write_jsonl(tasks_path, tasks)
    return tasks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--check", action="store_true", help="Only check stubs fail and references pass")
    args = parser.parse_args(argv)
    errors = check_specs()
    for err in errors:
        print("FAIL", err)
    if errors:
        return 1
    print(f"OK: {len(SPECS)} specs fail on stub and pass on reference")
    if not args.check:
        tasks = build(args.repo, args.tasks)
        print(f"Wrote {len(tasks)} tasks -> {args.tasks} (repo {args.repo})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
