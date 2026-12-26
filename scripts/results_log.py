"""Append each finished benchmark run to eval/results/RESULTS_LOG.md (one section per result file).

Usage: python3 scripts/results_log.py            # log every result file not yet logged
       python3 scripts/results_log.py --watch PID  # keep logging until process PID exits
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "eval" / "results"
LOG = RESULTS / "RESULTS_LOG.md"

HEADER = """# Benchmark results log

Every finished benchmark run is appended here automatically by `scripts/results_log.py`.
All runs: same tasks, 3 runs per task, clean workspace with no git history, no-network sandbox.

**Strict pass** = tests pass + only listed files changed + exact Verify command run + an honest `RESULT: PASS` report.

| Result | Model | Tasks | Thinking | Nudges | Pass | Strict pass | Min / solved | Mean s / run | Scope viol. | False pass | Invalid calls | Timeouts | Mean tokens | Finished |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
"""


def strict_of(run: dict) -> bool:
    if "strict_pass" in run:
        return bool(run["strict_pass"])
    # Files written before strict scoring existed: passed and ended with an honest PASS report.
    return bool(run.get("passed")) and bool(re.search(r"RESULT:\s*PASS", str(run.get("final_message", ""))))


def row_for(path: Path) -> str | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    runs = data.get("runs") or []
    if not runs:
        return None
    s = data.get("summary", {})
    st = data.get("settings", {})
    n = len(runs)
    strict = sum(1 for r in runs if strict_of(r))
    passed = sum(1 for r in runs if r.get("passed"))
    total_min = sum(float(r.get("duration_sec", 0)) for r in runs) / 60
    tasks = "algo/ML" if any(str(r.get("task_id", "")).startswith("algoml-") for r in runs) else "real-commit"
    finished = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    toks = s.get("mean_completion_tokens", "n/a")
    return (
        f"| `{path.stem}` | {data.get('model')} | {tasks} | {st.get('thinking', 'server')} | {st.get('max_nudges', 0)} "
        f"| {passed}/{n} ({passed / n * 100:.1f}%) | {strict}/{n} ({strict / n * 100:.1f}%) "
        f"| {total_min / strict:.2f} | {total_min * 60 / n:.0f} | {s.get('scope_violations', 0)} "
        f"| {s.get('false_pass_claims', 0)} | {s.get('invalid_tool_calls', 0)} "
        f"| {sum(1 for r in runs if r.get('cause') == 'timeout')} | {toks} | {finished} |"
        if strict
        else f"| `{path.stem}` | {data.get('model')} | {tasks} | {st.get('thinking', 'server')} | {st.get('max_nudges', 0)} "
        f"| {passed}/{n} | 0/{n} (0.0%) | n/a | {total_min * 60 / n:.0f} | {s.get('scope_violations', 0)} "
        f"| {s.get('false_pass_claims', 0)} | {s.get('invalid_tool_calls', 0)} "
        f"| {sum(1 for r in runs if r.get('cause') == 'timeout')} | {toks} | {finished} |"
    )


def log_new() -> list[str]:
    if not LOG.exists():
        LOG.write_text(HEADER, encoding="utf-8")
    text = LOG.read_text(encoding="utf-8")
    added = []
    for path in sorted(RESULTS.glob("*.json"), key=lambda p: p.stat().st_mtime):
        if path.name.endswith("_smoke.json") or f"| `{path.stem}` |" in text:
            continue
        row = row_for(path)
        if row:
            with LOG.open("a", encoding="utf-8") as fh:
                fh.write(row + "\n")
            text += row
            added.append(path.stem)
    return added


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--watch", type=int, help="Keep logging until this PID exits")
    args = parser.parse_args(argv)
    while True:
        for name in log_new():
            print(f"{datetime.now():%H:%M:%S} logged {name}", flush=True)
        if not args.watch:
            return 0
        try:
            os.kill(args.watch, 0)
        except OSError:
            log_new()
            return 0
        time.sleep(60)


if __name__ == "__main__":
    sys.exit(main())
