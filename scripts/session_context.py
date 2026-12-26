#!/usr/bin/env python3
"""Session context manager with 25% token-usage checkpoints and automatic session rollover.

Maintains `<project_dir>/session_context/` for both `planner` and `executor` models:
- `session_context/latest.md`: active context & handoff auto-served to new sessions
- `session_context/planner.md`: persistent planner notes + auto-checkpoint metadata
- `session_context/executor.md`: persistent executor notes + auto-checkpoint metadata
- `session_context/session-NNN.md`: per-session 25% / 50% / 75% / rollover history
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Callable

DEFAULT_STATE_FILE = Path(os.environ.get("ADDY_SESSION_STATE") or os.environ.get("STATE_FILE", "/tmp/coder-30b-server.json"))
DEFAULT_ROLLOVER_PCT = int(os.environ.get("ADDY_ROLLOVER_PCT", "85"))
MILESTONES = (25, 50, 75)
AUTO_MARKER = "## Auto-Checkpoint"

OPENCODE_SUBCOMMANDS = frozenset({
    "upgrade", "update", "uninstall", "acp", "api", "debug", "auth",
    "mcp", "plugin", "models", "stats", "mini", "run", "session",
    "service", "reload", "machine", "pair", "serve",
})


def parse_plan_counts(plan_path: Path) -> tuple[int, int, int, str]:
    """Return (done_count, todo_count, blocked_count, first_open_step)."""
    if not plan_path.is_file():
        return 0, 0, 0, "no PLAN.md"
    text = plan_path.read_text(encoding="utf-8", errors="replace")
    steps = re.findall(r"^###\s+(.+)$", text, flags=re.MULTILINE)
    statuses = re.findall(r"^-\s+\*\*Status:\*\*\s*([^\r\n]+)", text, flags=re.MULTILINE)
    done = sum(1 for s in statuses if s.strip().lower().startswith("done"))
    blocked = sum(1 for s in statuses if s.strip().lower().startswith("blocked"))
    todo = sum(1 for s in statuses if s.strip().lower().startswith("todo"))
    first_open = "none"
    for idx, st in enumerate(statuses):
        if st.strip().lower().startswith(("todo", "blocked")):
            first_open = steps[idx] if idx < len(steps) else f"step {idx + 1}"
            break
    return done, todo, blocked, first_open


def query_slot_usage(host: str, port: int) -> tuple[int, int, float]:
    """Return (used_tokens, n_ctx, pct) from llama-server /slots."""
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/slots", timeout=1.5) as resp:
            slots = json.loads(resp.read().decode("utf-8"))
        if not slots:
            return 0, 0, 0.0
        slot = slots[0]
        n_ctx = int(slot.get("n_ctx", 0))
        used = int(slot.get("n_prompt_tokens_cache", 0)) + int(slot.get("n_prompt_tokens_processed", 0))
        pct = (used / n_ctx * 100.0) if n_ctx > 0 else 0.0
        return used, n_ctx, pct
    except Exception:
        return 0, 0, 0.0


def read_server_state(state_file: Path = DEFAULT_STATE_FILE) -> dict[str, object]:
    """Read active llama-server state JSON, returning empty dict if unavailable."""
    if not state_file.is_file():
        return {}
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _git_summary(project_dir: Path) -> str:
    """Return compact git status -s output or fallback label."""
    try:
        proc = subprocess.run(
            ["git", "status", "-s"],
            cwd=str(project_dir),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode != 0:
            return "(not a git repo)"
        return proc.stdout.strip() or "(clean)"
    except Exception:
        return "(no git)"


def _extract_model_notes(role_path: Path) -> str:
    """Return the model-managed section of planner.md or executor.md above AUTO_MARKER."""
    if not role_path.is_file():
        return ""
    text = role_path.read_text(encoding="utf-8", errors="replace")
    if AUTO_MARKER in text:
        text = text.split(AUTO_MARKER, 1)[0]
    return text.strip()


def _default_role_header(tier: str) -> str:
    """Return initial model-managed template for planner.md or executor.md."""
    title = "Planner Session Context" if tier == "planner" else "Executor Session Context"
    if tier == "planner":
        return (
            f"# {title}\n\n"
            "## Session Notes (Model-Managed)\n"
            "- **Goal:** (update with current planning/debugging goal)\n"
            "- **Architecture & Decisions:** (update at 25% milestones)\n"
            "- **Open Questions / Blockers:** (none)\n"
            "- **Next Step:** (update before rollover)\n"
        )
    return (
        f"# {title}\n\n"
        "## Session Notes (Model-Managed)\n"
        "- **Active Step:** (update with current PLAN.md step or task)\n"
        "- **Files in Scope:** (list active files)\n"
        "- **Checks & Verify:** (latest command and result)\n"
        "- **Next Action:** (update at 25% milestones)\n"
    )


def update_role_context_file(
    session_dir: Path,
    *,
    tier: str,
    alias: str,
    session_num: int,
    milestone_pct: int,
    used_tokens: int,
    n_ctx: int,
    reason: str,
    plan_summary: str,
    timestamp: str,
) -> Path:
    """Update `session_context/<tier>.md`, preserving model-authored notes above AUTO_MARKER."""
    role_file = session_dir / f"{tier}.md"
    head = _extract_model_notes(role_file) or _default_role_header(tier)
    auto_block = (
        f"{AUTO_MARKER}\n"
        f"- **Updated:** {timestamp}\n"
        f"- **Session:** #{session_num}\n"
        f"- **Model:** `{alias}` (`{tier}`)\n"
        f"- **Trigger:** {reason} ({milestone_pct}%, {used_tokens}/{n_ctx} tokens)\n"
        f"- **PLAN.md:** {plan_summary}\n"
    )
    role_file.write_text(f"{head.rstrip()}\n\n{auto_block}", encoding="utf-8")
    return role_file


def next_session_number(session_dir: Path) -> int:
    """Return next 1-based session number based on existing `session-NNN.md` files."""
    if not session_dir.is_dir():
        return 1
    nums: list[int] = []
    for path in session_dir.iterdir():
        m = re.fullmatch(r"session-(\d+)\.md", path.name)
        if m:
            nums.append(int(m.group(1)))
    return (max(nums) + 1) if nums else 1


def write_session_context_checkpoint(
    project_dir: Path,
    *,
    tier: str = "executor",
    alias: str = "",
    session_num: int = 1,
    milestone_pct: int = 0,
    used_tokens: int = 0,
    n_ctx: int = 0,
    reason: str = "checkpoint",
    is_rollover: bool = False,
) -> dict[str, Path]:
    """Write/update `session_context/` markdown files and return their paths."""
    tier_norm = "planner" if tier == "planner" else "executor"
    alias_name = alias or tier_norm
    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    session_dir = project_dir / "session_context"
    session_dir.mkdir(parents=True, exist_ok=True)

    plan_path = project_dir / "PLAN.md"
    has_plan = plan_path.is_file()
    done, todo, blocked, first_open = parse_plan_counts(plan_path)
    plan_summary = (
        f"done={done}, todo={todo}, blocked={blocked}, next={first_open}"
        if has_plan
        else "no PLAN.md"
    )
    git_stat = _git_summary(project_dir)

    handoff_excerpt = ""
    handoff_path = project_dir / "HANDOFF.md"
    if handoff_path.is_file():
        handoff_excerpt = handoff_path.read_text(encoding="utf-8", errors="replace").strip()

    role_file = update_role_context_file(
        session_dir,
        tier=tier_norm,
        alias=alias_name,
        session_num=session_num,
        milestone_pct=milestone_pct,
        used_tokens=used_tokens,
        n_ctx=n_ctx,
        reason=reason,
        plan_summary=plan_summary,
        timestamp=timestamp,
    )

    session_file = session_dir / f"session-{session_num:03d}.md"
    entry = (
        f"### {timestamp} — {reason} ({milestone_pct}%, {used_tokens}/{n_ctx} tokens)\n"
        f"- **Tier:** `{tier_norm}` (`{alias_name}`)\n"
        f"- **PLAN.md:** {plan_summary}\n"
        f"- **Rollover:** {'yes' if is_rollover else 'no'}\n"
    )
    if session_file.is_file():
        existing = session_file.read_text(encoding="utf-8", errors="replace").rstrip()
        session_file.write_text(f"{existing}\n\n{entry}", encoding="utf-8")
    else:
        header = f"# Session #{session_num:03d} Context Log\n\n"
        session_file.write_text(f"{header}{entry}", encoding="utf-8")

    planner_notes = _extract_model_notes(session_dir / "planner.md")
    executor_notes = _extract_model_notes(session_dir / "executor.md")

    latest_lines = [
        "# Active Session Context (`session_context/latest.md`)",
        "",
        f"- **Updated:** {timestamp}",
        f"- **Session:** #{session_num:03d}",
        f"- **Active Tier:** `{tier_norm}` (`{alias_name}`)",
        f"- **Context Usage:** {milestone_pct}% ({used_tokens}/{n_ctx} tokens)",
        f"- **Trigger:** {reason}",
        f"- **Auto-Serve Rollover:** {'yes' if is_rollover else 'no'}",
        f"- **PLAN.md:** {plan_summary}",
        "",
        "## Working Tree",
        "```text",
        git_stat,
        "```",
    ]
    if planner_notes:
        latest_lines.extend(["", "## Planner Context (`session_context/planner.md`)", planner_notes])
    if executor_notes:
        latest_lines.extend(["", "## Executor Context (`session_context/executor.md`)", executor_notes])
    if handoff_excerpt:
        latest_lines.extend(["", "## Latest HANDOFF.md", handoff_excerpt])
    latest_lines.extend([
        "",
        "## Resume Instructions",
        f"1. Read `session_context/latest.md` and `session_context/{tier_norm}.md`.",
        "2. Continue from the active task/step without repeating completed work.",
        f"3. Update `session_context/{tier_norm}.md` and `session_context/latest.md` at every 25% context milestone.",
    ])

    latest_file = session_dir / "latest.md"
    latest_file.write_text("\n".join(latest_lines) + "\n", encoding="utf-8")

    return {
        "dir": session_dir,
        "latest": latest_file,
        "role": role_file,
        "session": session_file,
    }


def build_resume_prompt(
    project_dir: Path,
    *,
    tier: str,
    session_num: int,
    mode: str,
    rolled_over: bool = False,
    user_prompt: str | None = None,
) -> str:
    """Build prompt that auto-serves `session_context/latest.md` to a new session."""
    tier_norm = "planner" if tier == "planner" else "executor"
    latest_rel = "session_context/latest.md"
    role_rel = f"session_context/{tier_norm}.md"
    prefix = (
        f"Context rolled over into fresh session #{session_num:03d}. "
        if rolled_over
        else f"Continuing session #{session_num:03d}. "
    )

    if user_prompt:
        return (
            f"{prefix}Read {latest_rel} and {role_rel} first to restore full context, "
            f"update {role_rel} at every 25% context usage, and continue:\n\n{user_prompt}"
        )

    if mode == "loop" and (project_dir / "PLAN.md").is_file():
        return (
            f"{prefix}Read {latest_rel}, {role_rel}, HANDOFF.md (if present), and PLAN.md. "
            f"Keep {role_rel} updated at every 25% context milestone. "
            "Run /autopilot from the first open todo step without stopping or asking."
        )

    return (
        f"{prefix}Read {latest_rel} and {role_rel} (plus HANDOFF.md/PLAN.md if present) "
        f"to restore full context, keep {role_rel} updated at every 25% context usage, "
        "and continue where the previous session left off."
    )


def _should_wrap_interactive(opencode_args: list[str]) -> bool:
    """Return True if `opencode_args` launches the interactive TUI rather than a one-shot subcommand."""
    for arg in opencode_args:
        if arg in ("-h", "--help", "-v", "--version"):
            return False
        if not arg.startswith("-"):
            if arg in OPENCODE_SUBCOMMANDS:
                return False
            # Positional directory argument -> TUI
            return True
    return True


def _has_prompt_or_continue_flag(opencode_args: list[str]) -> bool:
    """Return True if caller already specified --prompt/-p, --continue/-c, or --session/-s."""
    return any(
        arg in ("-p", "--prompt", "-c", "--continue", "-s", "--session")
        or arg.startswith(("--prompt=", "--session="))
        for arg in opencode_args
    )


def _terminate_process(proc: subprocess.Popen[bytes]) -> None:
    """Gracefully terminate a child process on context rollover."""
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _monitor_process_context(
    proc: subprocess.Popen[bytes],
    *,
    project_dir: Path,
    tier: str,
    alias: str,
    session_num: int,
    host: str,
    port: int,
    rollover_pct: int,
    poll_interval: float,
    usage_fn: Callable[[str, int], tuple[int, int, float]] | None = None,
) -> bool:
    """Poll `usage_fn` while `proc` runs, writing 25%/50%/75% checkpoints. Return True if rolled over."""
    get_usage = usage_fn or query_slot_usage
    next_milestone = 25
    while proc.poll() is None:
        used, n_ctx, pct = get_usage(host, port)
        while next_milestone <= 75 and pct >= next_milestone:
            write_session_context_checkpoint(
                project_dir,
                tier=tier,
                alias=alias,
                session_num=session_num,
                milestone_pct=next_milestone,
                used_tokens=used,
                n_ctx=n_ctx,
                reason=f"{next_milestone}% context milestone",
                is_rollover=False,
            )
            print(
                f"[session_context] {tier} checkpoint at {next_milestone}% ({used}/{n_ctx} tokens)",
                file=sys.stderr,
            )
            next_milestone += 25

        if pct >= rollover_pct:
            write_session_context_checkpoint(
                project_dir,
                tier=tier,
                alias=alias,
                session_num=session_num,
                milestone_pct=int(pct),
                used_tokens=used,
                n_ctx=n_ctx,
                reason=f"context full rollover ({pct:.1f}% >= {rollover_pct}%)",
                is_rollover=True,
            )
            print(
                f"[session_context] {tier} context at {pct:.1f}% -> auto-serving fresh session #{session_num + 1:03d}",
                file=sys.stderr,
            )
            _terminate_process(proc)
            return True

        time.sleep(poll_interval)
    return False


def run_interactive_session(
    project_dir: Path,
    *,
    tier: str,
    alias: str,
    host: str,
    port: int,
    opencode_args: list[str],
    rollover_pct: int = DEFAULT_ROLLOVER_PCT,
    max_sessions: int = 24,
    poll_interval: float = 2.0,
) -> int:
    """Run interactive `opencode` TUI with 25% `session_context/` updates and auto-rollover."""
    if not _should_wrap_interactive(opencode_args):
        return subprocess.call(["opencode", *opencode_args], cwd=str(project_dir))

    session_dir = project_dir / "session_context"
    latest_file = session_dir / "latest.md"
    start_num = next_session_number(session_dir)
    rolled_over_prev = False

    for offset in range(max_sessions):
        session_num = start_num + offset
        cmd = ["opencode", *opencode_args]

        if rolled_over_prev or (latest_file.is_file() and not _has_prompt_or_continue_flag(opencode_args)):
            # Strip any previous -p/--prompt on rollover so the new session auto-serves latest.md
            if rolled_over_prev:
                filtered: list[str] = []
                skip_next = False
                for arg in opencode_args:
                    if skip_next:
                        skip_next = False
                        continue
                    if arg in ("-p", "--prompt"):
                        skip_next = True
                        continue
                    if arg.startswith("--prompt="):
                        continue
                    filtered.append(arg)
                cmd = ["opencode", *filtered]

            resume_prompt = build_resume_prompt(
                project_dir,
                tier=tier,
                session_num=session_num,
                mode="interactive",
                rolled_over=rolled_over_prev,
            )
            cmd.extend(["--prompt", resume_prompt])

        proc = subprocess.Popen(cmd, cwd=str(project_dir))
        rolled_over = _monitor_process_context(
            proc,
            project_dir=project_dir,
            tier=tier,
            alias=alias,
            session_num=session_num,
            host=host,
            port=port,
            rollover_pct=rollover_pct,
            poll_interval=poll_interval,
        )

        if rolled_over:
            rolled_over_prev = True
            continue

        used, n_ctx, pct = query_slot_usage(host, port)
        write_session_context_checkpoint(
            project_dir,
            tier=tier,
            alias=alias,
            session_num=session_num,
            milestone_pct=int(pct),
            used_tokens=used,
            n_ctx=n_ctx,
            reason="session ended",
            is_rollover=False,
        )
        return proc.returncode or 0

    print("[session_context] Reached max interactive rollover sessions.", file=sys.stderr)
    return 1


def run_loop_session(
    project_dir: Path,
    *,
    tier: str,
    alias: str,
    host: str,
    port: int,
    rollover_pct: int = DEFAULT_ROLLOVER_PCT,
    max_sessions: int = 12,
    poll_interval: float = 2.0,
    custom_prompt: str | None = None,
) -> int:
    """Run unattended `opencode run --standalone` loop with 25% checkpoints and auto-rollover."""
    has_plan = (project_dir / "PLAN.md").is_file()
    if not has_plan and not custom_prompt:
        print(f"No PLAN.md found in {project_dir} (pass --prompt to run without PLAN.md)", file=sys.stderr)
        return 2

    session_dir = project_dir / "session_context"
    start_num = next_session_number(session_dir)
    rolled_over_prev = False

    for offset in range(max_sessions):
        session_num = start_num + offset
        if has_plan and not custom_prompt:
            done, todo, blocked, first_open = parse_plan_counts(project_dir / "PLAN.md")
            if todo == 0:
                print(f"PLAN.md finished: done={done}, blocked={blocked}.")
                return 0 if blocked == 0 else 1
            if blocked > 0:
                print(f"Stopping on blocked step: {first_open}")
                return 1

        prompt = build_resume_prompt(
            project_dir,
            tier=tier,
            session_num=session_num,
            mode="loop",
            rolled_over=rolled_over_prev,
            user_prompt=custom_prompt,
        )
        cmd = ["opencode", "run", "--standalone"]
        latest_file = session_dir / "latest.md"
        if latest_file.is_file():
            cmd.extend(["--file", str(latest_file)])
        cmd.append(prompt)

        proc = subprocess.Popen(cmd, cwd=str(project_dir))
        rolled_over = _monitor_process_context(
            proc,
            project_dir=project_dir,
            tier=tier,
            alias=alias,
            session_num=session_num,
            host=host,
            port=port,
            rollover_pct=rollover_pct,
            poll_interval=poll_interval,
        )

        if rolled_over:
            rolled_over_prev = True
            continue

        used, n_ctx, pct = query_slot_usage(host, port)
        write_session_context_checkpoint(
            project_dir,
            tier=tier,
            alias=alias,
            session_num=session_num,
            milestone_pct=int(pct),
            used_tokens=used,
            n_ctx=n_ctx,
            reason="session ended",
            is_rollover=False,
        )
        if custom_prompt:
            return proc.returncode or 0
        rolled_over_prev = False

    print("Reached max_sessions limit.", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage session_context/ checkpoints and auto-rollover.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ckpt = sub.add_parser("checkpoint", help="Write a session_context/ checkpoint")
    p_ckpt.add_argument("dir", nargs="?", default=".")
    p_ckpt.add_argument("--tier", choices=("executor", "planner"), default="executor")
    p_ckpt.add_argument("--alias", default="")
    p_ckpt.add_argument("--session", type=int, default=0)
    p_ckpt.add_argument("--pct", type=int, default=25)
    p_ckpt.add_argument("--used", type=int, default=0)
    p_ckpt.add_argument("--n-ctx", type=int, default=0)
    p_ckpt.add_argument("--reason", default="manual checkpoint")
    p_ckpt.add_argument("--rollover", action="store_true")

    for name in ("interactive", "loop"):
        p_run = sub.add_parser(name, help=f"Run {name} session with 25%% checkpoints and rollover")
        p_run.add_argument("dir", nargs="?", default=".")
        p_run.add_argument("--tier", choices=("executor", "planner"), default="executor")
        p_run.add_argument("--rollover-pct", type=int, default=DEFAULT_ROLLOVER_PCT)
        p_run.add_argument("--max-sessions", type=int, default=12)
        p_run.add_argument("--poll-interval", type=float, default=2.0)
        p_run.add_argument("--prompt", default=None)
        p_run.add_argument("--dry-run", action="store_true")
        if name == "interactive":
            p_run.add_argument("opencode_args", nargs=argparse.REMAINDER)

    args = parser.parse_args(argv)
    project_dir = Path(args.dir).resolve()
    st = read_server_state()
    host = str(st.get("host", "127.0.0.1"))
    port = int(st.get("port", 8080))
    alias = str(st.get("alias", args.tier))

    if args.command == "checkpoint":
        s_num = args.session or next_session_number(project_dir / "session_context")
        paths = write_session_context_checkpoint(
            project_dir,
            tier=args.tier,
            alias=args.alias or alias,
            session_num=s_num,
            milestone_pct=args.pct,
            used_tokens=args.used,
            n_ctx=args.n_ctx,
            reason=args.reason,
            is_rollover=args.rollover,
        )
        print(f"Wrote {paths['latest']}")
        return 0

    if args.dry_run:
        s_num = next_session_number(project_dir / "session_context")
        paths = write_session_context_checkpoint(
            project_dir,
            tier=args.tier,
            alias=alias,
            session_num=s_num,
            milestone_pct=25,
            used_tokens=10240,
            n_ctx=40960 if args.tier == "executor" else 81920,
            reason="dry-run",
            is_rollover=False,
        )
        print(f"Wrote checkpoint -> {paths['latest']}")
        return 0

    if args.command == "interactive":
        oc_args = list(getattr(args, "opencode_args", []) or [])
        if oc_args and oc_args[0] == "--":
            oc_args = oc_args[1:]
        return run_interactive_session(
            project_dir,
            tier=args.tier,
            alias=alias,
            host=host,
            port=port,
            opencode_args=oc_args,
            rollover_pct=args.rollover_pct,
            max_sessions=args.max_sessions,
            poll_interval=args.poll_interval,
        )

    return run_loop_session(
        project_dir,
        tier=args.tier,
        alias=alias,
        host=host,
        port=port,
        rollover_pct=args.rollover_pct,
        max_sessions=args.max_sessions,
        poll_interval=args.poll_interval,
        custom_prompt=args.prompt,
    )


if __name__ == "__main__":
    raise SystemExit(main())
