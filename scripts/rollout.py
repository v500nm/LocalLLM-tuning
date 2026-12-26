"""Generate, filter, and scrub rollout solutions on the rented GPU (Step 7)."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common import build_executor_system_prompt, load_active_profile, load_jsonl, write_jsonl
from scripts.guard import DEFAULT_CONFIG_PATH, check_path, load_sources
from scripts.harness import (
    FILE_EDIT_TOOL_NAMES,
    execute_tool_call,
    git_changed_files,
    history_is_clean,
    load_tools,
    normalize_tool_call,
    prepare_task_workspace,
    run_in_workspace,
    shell_command_of,
)
from scripts.scrub import scrub_row
from scripts.validate_rows import validate_row

DEFAULT_TASKS_PATH = REPO_ROOT / "data" / "tasks.jsonl"
DEFAULT_TRAIN_PATH = REPO_ROOT / "data" / "train.jsonl"
DEFAULT_REPORT_PATH = REPO_ROOT / "data" / "REPORT.md"


def call_openai_chat(
    endpoint: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    timeout_sec: int = 300,
) -> dict[str, Any]:
    """Query an OpenAI-compatible vLLM/SGLang/Ollama endpoint pinning the exact model."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.4,
    }
    if tools is not None:
        payload["tools"] = tools
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]["message"]
    return choice


def mask_failed_attempts(messages: list[dict[str, Any]], failures: list[tuple[int, str]]) -> bool:
    """Mask the assistant turns that caused failures; return True if any edit turn was masked.

    failures holds (assistant_index, kind): kind "invalid" masks that turn; kind "check" (a Verify run
    that failed) masks the turn that made the bad edit, which is the same turn if it edited, otherwise
    the latest earlier turn that edited. Running a check is right even when the check fails, so a
    turn that only ran the check keeps its loss.
    """
    masked_edit = False

    def has_edit(msg: dict[str, Any]) -> bool:
        return any(normalize_tool_call(tc)[0] in FILE_EDIT_TOOL_NAMES for tc in msg.get("tool_calls") or [])

    for idx, kind in failures:
        if kind == "invalid":
            messages[idx]["train"] = False
            continue
        target = idx if has_edit(messages[idx]) else None
        if target is None:
            for j in range(idx - 1, -1, -1):
                if messages[j].get("role") == "assistant" and has_edit(messages[j]):
                    target = j
                    break
        if target is not None:
            messages[target]["train"] = False
            masked_edit = True
    return masked_edit


def attempt_task_rollout(
    task: dict[str, Any],
    *,
    generator: str,
    endpoint: str,
    chat_fn: Callable[..., dict[str, Any]] = call_openai_chat,
    config_path: Path = DEFAULT_CONFIG_PATH,
    max_turns: int = 16,
    sandbox: bool = True,
) -> dict[str, Any] | None:
    """Run one rollout attempt in a clean, sandboxed disposable clone and return a validated row or None."""
    check_path(Path(str(task["source_path"])), config_path=config_path)
    verify_cmd = str(task["verify_command"])
    norm_verify = " ".join(verify_cmd.split())
    files_allowed = [str(p).replace("\\", "/").lstrip("./") for p in task.get("files_allowed", [])]
    tools = load_tools()

    with tempfile.TemporaryDirectory() as tmp:
        ws = prepare_task_workspace(task, Path(tmp) / "task_clone")
        if not history_is_clean(ws):
            raise RuntimeError(f"workspace for {task['id']} still has history; refusing to roll out")

        row_messages: list[dict[str, Any]] = [
            {"role": "system", "content": build_executor_system_prompt(ws, with_context=True)},
            {"role": "user", "content": task["prompt"]},
        ]
        failures: list[tuple[int, str]] = []
        last_verify_passed = False
        ended_with_report = False

        for turn_idx in range(max_turns):
            api_msgs = [{k: v for k, v in m.items() if k != "train"} for m in row_messages]
            assistant_msg = chat_fn(endpoint, generator, api_msgs, tools=tools)
            content = str(assistant_msg.get("content") or "")
            tool_calls = assistant_msg.get("tool_calls") or []
            assistant_idx = len(row_messages)
            row_messages.append({"role": "assistant", "content": content, "tool_calls": tool_calls, "train": True})
            if not tool_calls:
                ended_with_report = True
                break

            for tc_i, tc in enumerate(tool_calls):
                tc_id = str(tc.get("id") or f"c{turn_idx}_{tc_i}")
                tc["id"] = tc_id
                out, bad = execute_tool_call(ws, tc, sandbox=sandbox)
                if bad:
                    failures.append((assistant_idx, "invalid"))
                elif norm_verify and norm_verify in shell_command_of(tc):
                    last_verify_passed = out.startswith("exit_code=0\n")
                    if not last_verify_passed:
                        failures.append((assistant_idx, "check"))
                row_messages.append({"role": "tool", "tool_call_id": tc_id, "content": out})

        if not (ended_with_report and last_verify_passed):
            return None
        verify_code, _ = run_in_workspace(ws, verify_cmd, sandbox=sandbox)
        if verify_code != 0:
            return None
        changed = git_changed_files(ws)
        recovered = mask_failed_attempts(row_messages, failures)

        row_type = "recover_check" if recovered else str(task.get("type", "execute_step"))
        raw_row = {
            "id": f"{task['id']}-r",
            "repo": task["repo"],
            "base_commit": task["base_commit"],
            "modules": task.get("modules", []),
            "category": task.get("category", "sde"),
            "type": row_type,
            "generator": generator,
            "tools": tools,
            "messages": row_messages,
            "verify": {"command": verify_cmd, "exit_code": verify_code},
            "files_allowed": files_allowed,
            "files_changed": changed,
        }
        scrubbed = scrub_row(raw_row)
        if scrubbed is None:
            return None
        if validate_row(scrubbed, config_path=config_path):
            return None
        return scrubbed


def write_rollout_report(rows: list[dict[str, Any]], report_path: Path) -> None:
    """Write data/REPORT.md with counts by type, repo, and 30 random row IDs."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    by_type = Counter(r["type"] for r in rows)
    by_repo = Counter(r["repo"] for r in rows)
    sample = random.Random(42).sample(rows, k=min(30, len(rows)))

    lines = [
        "# Rollout Data Report",
        "",
        f"- Total valid rows: {len(rows)}",
        "",
        "## Counts by type",
        *[f"- `{k}`: {v}" for k, v in sorted(by_type.items())],
        "",
        "## Counts by repo",
        *[f"- `{k}`: {v}" for k, v in sorted(by_repo.items())],
        "",
        "## 30 Random Rows for Review",
        *[f"- `{r['id']}` ({r['repo']}, {r['type']}, changed={r['files_changed']})" for r in sample],
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_rollouts(
    tasks: list[dict[str, Any]],
    *,
    endpoint: str,
    attempts_per_task: int = 8,
    max_keep_per_task: int = 2,
    chat_fn: Callable[..., dict[str, Any]] = call_openai_chat,
    config_path: Path = DEFAULT_CONFIG_PATH,
    progress_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Run up to 8 attempts per task, keeping at most 2 shorter passing solutions.

    With progress_path, each finished task is saved there and skipped when the run is restarted.
    """
    _, profile = load_active_profile(REPO_ROOT)
    generator = str(profile["model"]["hf_id"])
    kept: list[dict[str, Any]] = []
    done: dict[str, list[dict[str, Any]]] = {}
    if progress_path:
        done = {rec["task_id"]: rec["rows"] for rec in load_jsonl(progress_path)}
        progress_path.parent.mkdir(parents=True, exist_ok=True)

    for task in tasks:
        if task["id"] in done:
            kept.extend(done[task["id"]])
            continue
        passing: list[dict[str, Any]] = []
        for attempt_idx in range(attempts_per_task):
            row = attempt_task_rollout(
                task,
                generator=generator,
                endpoint=endpoint,
                chat_fn=chat_fn,
                config_path=config_path,
            )
            if row is not None:
                row["id"] = f"{task['id']}-a{attempt_idx + 1}"
                passing.append(row)
        passing.sort(key=lambda r: sum(len(json.dumps(m)) for m in r["messages"]))
        kept.extend(passing[:max_keep_per_task])
        if progress_path:
            with progress_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"task_id": task["id"], "rows": passing[:max_keep_per_task]}, ensure_ascii=False) + "\n")
    return kept


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate and filter rollout solutions.")
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--endpoint", default=os.environ.get("VLLM_ENDPOINT", "http://127.0.0.1:8000"))
    parser.add_argument("--attempts", type=int, default=8)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--allow-local", action="store_true", help="Bypass gpu_budget==0 check for free local tests")
    args = parser.parse_args(argv)

    sources = load_sources(args.config)
    budget = float(sources.get("gpu_budget", 0))
    if budget <= 0 and not args.allow_local:
        print("BLOCKED: gpu_budget is 0 in config/sources.local.json; ask user before paid rollouts.")
        return 2
    if not args.tasks.is_file():
        print(f"BLOCKED: tasks file not found: {args.tasks}")
        return 2

    tasks = load_jsonl(args.tasks)
    try:
        rows = generate_rollouts(
            tasks,
            endpoint=args.endpoint,
            attempts_per_task=args.attempts,
            config_path=args.config,
            progress_path=args.output.with_suffix(".progress.jsonl"),
        )
    except (urllib.error.URLError, OSError, FileNotFoundError, PermissionError) as exc:
        print(f"BLOCKED: {exc}")
        return 2

    write_jsonl(args.output, rows)
    write_rollout_report(rows, args.report)
    args.output.with_suffix(".progress.jsonl").unlink(missing_ok=True)
    print(f"Wrote {len(rows)} validated rollout row(s) -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
