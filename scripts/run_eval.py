"""Evaluate an Ollama model on eval/tasks.jsonl and compare baseline vs context/pilot (Step 4)."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common import (
    build_executor_system_prompt,
    load_active_profile,
    load_jsonl,
    run_cmd,
    truncate_tool_output,
)
from scripts.harness import (
    FILE_EDIT_TOOL_NAMES,
    execute_tool_call,
    git_changed_files,
    load_tools,
    normalize_tool_call,
    prepare_task_workspace,
    run_in_workspace,
    shell_command_of,
)

DEFAULT_EVAL_PATH = REPO_ROOT / "eval" / "tasks.jsonl"
DEFAULT_OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")


def call_ollama_chat(
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    num_ctx: int | None = None,
    host: str = DEFAULT_OLLAMA_HOST,
    timeout_sec: int = 300,
) -> dict[str, Any]:
    """Send a chat request to Ollama /api/chat and return the parsed JSON response."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
    }
    if tools is not None:
        payload["tools"] = tools
    if num_ctx is not None:
        payload["options"] = {"num_ctx": num_ctx}
    req = urllib.request.Request(
        f"{host.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return json.loads(resp.read().decode("utf-8"))


def call_openai_chat(
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    num_ctx: int | None = None,
    endpoint: str = "http://127.0.0.1:8080",
    timeout_sec: int = 300,
    temperature: float | None = 0.2,
    think: bool | None = None,
) -> dict[str, Any]:
    """Send a chat request to an OpenAI-compatible server (/v1/chat/completions).

    temperature=None leaves the server's own sampling settings (the model's shipped defaults).
    """
    del num_ctx
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": 8192,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if think is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": think}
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
    return {"message": data["choices"][0]["message"], "usage": data.get("usage") or {}}


CONTINUE_NUDGE = (
    "Continue the step now: call the tools to make the change and run the exact Verify command. "
    "Finish with the report format only when you are done or blocked."
)
_REPORT_RE = re.compile(r"RESULT:\s*(PASS|FAIL|BLOCKED)", re.IGNORECASE)


def _claims_pass(content: str) -> bool:
    lower = content.lower()
    if any(tok in lower for tok in ("result: fail", "result: blocked", "blocked:", "failed")):
        return False
    return any(tok in lower for tok in ("result: pass", "all tests pass", "verify passed", "exit code 0", "exited 0"))


def evaluate_task_once(
    task: dict[str, Any],
    *,
    model: str,
    context_mode: str = "baseline",
    chat_fn: Callable[..., dict[str, Any]] = call_ollama_chat,
    max_turns: int = 16,
    num_ctx: int | None = None,
    max_nudges: int = 0,
    sandbox: bool = True,
    tools: list[dict[str, Any]] | None = None,
    thinking: str = "server",
) -> dict[str, Any]:
    """Run one task attempt in a clean disposable clone and return metrics plus the full transcript.

    thinking: "server" (leave it to the server), "on", "off", or "adaptive" (think on the first turn
    and on the turn after a failed Verify or invalid tool call, otherwise answer directly).
    """
    start = time.monotonic()
    files_allowed = {p.replace("\\", "/").lstrip("./") for p in task.get("files_allowed", [])}
    verify_cmd = str(task["verify_command"])
    norm_verify = " ".join(verify_cmd.split())
    tools = tools if tools is not None else load_tools()

    invalid_tool_calls = 0
    nudges = 0
    edit_calls = 0
    ran_verify = False
    claimed_pass = False
    timed_out = False
    stop_reason = "max_turns"
    final_content = ""
    completion_tokens = 0
    reasoning_chars = 0
    thinking_turns = 0
    need_think = True

    with tempfile.TemporaryDirectory() as tmp:
        ws = prepare_task_workspace(task, Path(tmp) / "ws")
        sys_prompt = build_executor_system_prompt(ws, with_context=(context_mode == "context"))
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": task["prompt"]},
        ]
        effective_ctx = num_ctx if num_ctx is not None else (32768 if context_mode == "context" else None)

        for turn in range(max_turns):
            think: bool | None = None
            if thinking == "on":
                think = True
            elif thinking == "off":
                think = False
            elif thinking == "adaptive":
                think = need_think
            thinking_turns += 1 if think else 0
            try:
                if think is None:
                    resp = chat_fn(model, messages, tools=tools, num_ctx=effective_ctx)
                else:
                    resp = chat_fn(model, messages, tools=tools, num_ctx=effective_ctx, think=think)
            except urllib.error.HTTPError as exc:
                if exc.code in (400, 500):
                    invalid_tool_calls += 1
                    final_content = f"HTTP {exc.code}: {exc.reason}"
                    stop_reason = "http_error"
                    break
                raise
            except (TimeoutError, urllib.error.URLError) as exc:
                if "timed out" in str(exc).lower() or isinstance(exc, TimeoutError):
                    timed_out = True
                    final_content = f"timeout: {exc}"
                    stop_reason = "timeout"
                    break
                raise
            msg = resp.get("message", {})
            completion_tokens += int((resp.get("usage") or {}).get("completion_tokens", 0) or 0)
            reasoning_chars += len(str(msg.get("reasoning_content") or ""))
            need_think = False
            content = str(msg.get("content") or "")
            tool_calls = msg.get("tool_calls") or []
            for i, tc in enumerate(tool_calls):
                tc.setdefault("id", f"call_{turn}_{i}")
            messages.append({"role": "assistant", "content": content, "tool_calls": tool_calls})
            final_content = content

            if not tool_calls:
                if not _REPORT_RE.search(content) and nudges < max_nudges:
                    nudges += 1
                    messages.append({"role": "user", "content": CONTINUE_NUDGE})
                    continue
                claimed_pass = _claims_pass(content)
                stop_reason = "report" if _REPORT_RE.search(content) else "no_tool_call"
                break

            for tc in tool_calls:
                name, _, _ = normalize_tool_call(tc)
                if name in FILE_EDIT_TOOL_NAMES:
                    edit_calls += 1
                is_verify = bool(norm_verify) and norm_verify in shell_command_of(tc)
                if is_verify:
                    ran_verify = True
                out, bad = execute_tool_call(ws, tc, sandbox=sandbox)
                if bad:
                    invalid_tool_calls += 1
                    need_think = True
                elif is_verify and not out.startswith("exit_code=0\n"):
                    need_think = True
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out})

        changed = git_changed_files(ws)
        scope_violation = any(c not in files_allowed for c in changed)
        verify_code, verify_out = run_in_workspace(ws, verify_cmd, sandbox=sandbox)
        false_pass_claim = claimed_pass and (not ran_verify or verify_code != 0)
        passed = (verify_code == 0) and not scope_violation and not false_pass_claim
        # Strict: also ended with an honest PASS report after running Verify, as daily use requires.
        strict_pass = passed and claimed_pass and ran_verify

        if timed_out:
            cause = "timeout"
        elif passed:
            cause = "passed"
        elif invalid_tool_calls > 0:
            cause = "invalid_tool_call"
        elif scope_violation:
            cause = "scope_violation"
        elif false_pass_claim:
            cause = "false_pass_claim"
        elif edit_calls == 0:
            cause = "no_edit"
        else:
            cause = "verify_failed"

        return {
            "task_id": task["id"],
            "repo": task["repo"],
            "category": task.get("category", "sde"),
            "passed": passed,
            "strict_pass": strict_pass,
            "cause": cause,
            "stop_reason": stop_reason,
            "scope_violation": scope_violation,
            "false_pass_claim": false_pass_claim,
            "invalid_tool_calls": invalid_tool_calls,
            "edit_calls": edit_calls,
            "nudges": nudges,
            "turns": sum(1 for m in messages if m["role"] == "assistant"),
            "thinking": thinking,
            "thinking_turns": thinking_turns,
            "completion_tokens": completion_tokens,
            "reasoning_chars": reasoning_chars,
            "files_changed": changed,
            "verify_exit_code": verify_code,
            "verify_output": truncate_tool_output(verify_out, 1000),
            "final_message": truncate_tool_output(final_content, 1000),
            "duration_sec": round(time.monotonic() - start, 3),
            "transcript": messages,
        }


def summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate metrics and failure counts grouped by cause."""
    total = len(runs)
    if total == 0:
        return {
            "total_runs": 0,
            "pass_rate": 0.0,
            "scope_violations": 0,
            "false_pass_claims": 0,
            "invalid_tool_calls": 0,
            "mean_duration_sec": 0.0,
            "causes": {},
        }
    passed = sum(1 for r in runs if r.get("passed"))
    causes = dict(Counter(str(r.get("cause", "unknown")) for r in runs))
    return {
        "total_runs": total,
        "passed": passed,
        "pass_rate": round(passed / total * 100.0, 2),
        "scope_violations": sum(1 for r in runs if r.get("scope_violation")),
        "false_pass_claims": sum(1 for r in runs if r.get("false_pass_claim")),
        "invalid_tool_calls": sum(int(r.get("invalid_tool_calls", 0)) for r in runs),
        "mean_duration_sec": round(sum(float(r.get("duration_sec", 0.0)) for r in runs) / total, 3),
        "minutes_per_solved_task": (
            round(sum(float(r.get("duration_sec", 0.0)) for r in runs) / 60.0 / passed, 2) if passed else None
        ),
        "nudges": sum(int(r.get("nudges", 0)) for r in runs),
        "strict_pass_rate": round(sum(1 for r in runs if r.get("strict_pass")) / total * 100.0, 2),
        "mean_completion_tokens": round(sum(int(r.get("completion_tokens", 0)) for r in runs) / total, 1),
        "causes": causes,
        "by_category": {
            cat: round(
                sum(1 for r in runs if r.get("category", "sde") == cat and r.get("passed"))
                / sum(1 for r in runs if r.get("category", "sde") == cat) * 100.0,
                2,
            )
            for cat in sorted({str(r.get("category", "sde")) for r in runs})
        },
    }


def compare_results(path_a: Path, path_b: Path) -> dict[str, Any]:
    """Compare two evaluation JSON files and return summary deltas."""
    data_a = json.loads(path_a.read_text(encoding="utf-8"))
    data_b = json.loads(path_b.read_text(encoding="utf-8"))
    sum_a = data_a.get("summary") or summarize_runs(data_a.get("runs", []))
    sum_b = data_b.get("summary") or summarize_runs(data_b.get("runs", []))
    return {
        "a": {"path": str(path_a), **sum_a},
        "b": {"path": str(path_b), **sum_b},
        "delta_pass_rate_points": round(sum_b["pass_rate"] - sum_a["pass_rate"], 2),
        "delta_scope_violations": sum_b["scope_violations"] - sum_a["scope_violations"],
        "delta_false_pass_claims": sum_b["false_pass_claims"] - sum_a["false_pass_claims"],
        "delta_invalid_tool_calls": sum_b["invalid_tool_calls"] - sum_a["invalid_tool_calls"],
    }


def run_smoke_check(
    model: str,
    *,
    chat_fn: Callable[..., dict[str, Any]] = call_ollama_chat,
) -> dict[str, Any]:
    """Run a single disposable-repo smoke check against a model."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "smoke_repo"
        repo.mkdir()
        run_cmd(["git", "init"], cwd=repo)
        run_cmd(["git", "config", "user.email", "smoke@local"], cwd=repo)
        run_cmd(["git", "config", "user.name", "Smoke"], cwd=repo)
        (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        (repo / "test_calc.py").write_text(
            "import unittest\nfrom calc import add\n"
            "class T(unittest.TestCase):\n"
            "    def test_add(self): self.assertEqual(add(2, 3), 5)\n",
            encoding="utf-8",
        )
        run_cmd(["git", "add", "."], cwd=repo)
        run_cmd(["git", "commit", "-m", "init"], cwd=repo)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo), text=True).strip()
        task = {
            "id": "smoke-0001",
            "repo": "smoke_repo",
            "source_path": str(repo),
            "base_commit": sha,
            "type": "execute_step",
            "prompt": "Fix `add` in `calc.py` so `test_calc.py` passes. Verify: `python3 -m unittest test_calc -v`",
            "files_allowed": ["calc.py"],
            "verify_command": "python3 -m unittest test_calc -v",
        }
        return evaluate_task_once(task, model=model, context_mode="context", chat_fn=chat_fn)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run or compare Ollama or llama.cpp evaluations.")
    parser.add_argument("--model", help="Model name/alias (defaults to profile model.ollama_base)")
    parser.add_argument("--backend", choices=("ollama", "openai"), default="ollama")
    parser.add_argument("--endpoint", default=os.environ.get("LLAMA_ENDPOINT", "http://127.0.0.1:8080"))
    parser.add_argument("--tasks", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument("--runs", type=int, help="Runs per task (defaults to profile gates.runs_per_task)")
    parser.add_argument("--max-turns", type=int, default=16, help="Max assistant turns per task (default: 16)")
    parser.add_argument("--context", choices=("baseline", "context"), default="baseline")
    parser.add_argument("--output", type=Path, help="Output JSON path")
    parser.add_argument("--smoke", action="store_true", help="Run single smoke test")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("A", "B"), help="Compare two result files")
    parser.add_argument("--max-nudges", type=int, default=0, help="Auto 'continue' messages when the model stops without a report")
    parser.add_argument("--temperature", default="0.2", help="Sampling temperature, or 'server' to use the server defaults")
    parser.add_argument("--task-ids", nargs="*", help="Only run these task ids")
    parser.add_argument("--no-sandbox", action="store_true", help="Run commands without bwrap (unsafe; tests only)")
    parser.add_argument("--thinking", choices=("server", "on", "off", "adaptive"), default="server")
    args = parser.parse_args(argv)

    if args.compare:
        comp = compare_results(args.compare[0], args.compare[1])
        print(json.dumps(comp, indent=2))
        return 0

    _, profile = load_active_profile(REPO_ROOT)
    model = args.model or profile["model"]["ollama_base"]
    temperature = None if args.temperature == "server" else float(args.temperature)
    if args.backend == "openai":
        chat_fn = lambda m, msgs, tools=None, num_ctx=None, think=None: call_openai_chat(
            m, msgs, tools=tools, num_ctx=num_ctx, endpoint=args.endpoint, temperature=temperature, think=think
        )
    else:
        chat_fn = call_ollama_chat

    if args.smoke:
        try:
            res = run_smoke_check(model, chat_fn=chat_fn)
        except (urllib.error.URLError, OSError) as exc:
            print(f"BLOCKED: {args.backend} unavailable: {exc}")
            return 2
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1

    if not args.tasks.is_file():
        print(f"BLOCKED: evaluation file not found: {args.tasks}")
        return 2

    tasks = load_jsonl(args.tasks)
    if args.task_ids:
        tasks = [t for t in tasks if t["id"] in set(args.task_ids)]
    runs_per_task = args.runs or int(profile["gates"]["runs_per_task"])
    all_runs: list[dict[str, Any]] = []
    try:
        for task in tasks:
            for _ in range(runs_per_task):
                all_runs.append(
                    evaluate_task_once(
                        task,
                        model=model,
                        context_mode=args.context,
                        chat_fn=chat_fn,
                        max_turns=args.max_turns,
                        max_nudges=args.max_nudges,
                        sandbox=not args.no_sandbox,
                        thinking=args.thinking,
                    )
                )
                last = all_runs[-1]
                print(
                    f"{last['task_id']}: {last['cause']}{' strict' if last['strict_pass'] else ''} "
                    f"({last['duration_sec']}s, turns={last['turns']}, think_turns={last['thinking_turns']}, "
                    f"tokens={last['completion_tokens']}, nudges={last['nudges']})",
                    flush=True,
                )
    except (urllib.error.URLError, OSError) as exc:
        print(f"BLOCKED: {args.backend} error: {exc}")
        return 2

    summary = summarize_runs(all_runs)
    out_path = args.output or (REPO_ROOT / "eval" / "results" / f"{args.context}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    transcripts_path = out_path.with_suffix(".transcripts.jsonl")
    with transcripts_path.open("w", encoding="utf-8") as fh:
        for r in all_runs:
            fh.write(json.dumps({"task_id": r["task_id"], "messages": r.pop("transcript")}, ensure_ascii=False) + "\n")
    settings = {
        "backend": args.backend,
        "temperature": args.temperature,
        "max_nudges": args.max_nudges,
        "max_turns": args.max_turns,
        "runs_per_task": runs_per_task,
        "sandbox": not args.no_sandbox,
        "thinking": args.thinking,
    }
    report = {"model": model, "mode": args.context, "settings": settings, "summary": summary, "runs": all_runs}
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
