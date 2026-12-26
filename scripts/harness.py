"""Shared agent harness: real OpenCode tool schemas, sandboxed tool execution and clean task workspaces.

Used by run_eval.py (Step 4/9), rollout.py (Step 7) and train.py (Step 8) so that evaluation,
training data and daily OpenCode use all see the same tools.
"""

from __future__ import annotations

import json
import shlex
import shutil
import sys
from pathlib import Path
from typing import Any

from scripts.common import REPO_ROOT, disposable_clone, run_cmd, truncate_tool_output

TOOLS_PATH = REPO_ROOT / "config" / "opencode_tools.json"
DEP_CACHE = REPO_ROOT / "runs" / "dep_cache"

# Harness-only aliases keep older rows, tests and result files readable.
_NAME_ALIASES = {"bash": "shell"}
_ARG_ALIASES = {"file_path": "path", "old_string": "oldString", "new_string": "newString", "replace_all": "replaceAll"}
EXECUTABLE_TOOLS = {"shell", "read", "edit", "write", "glob", "grep"}
SHELL_TOOL_NAMES = {"shell", "bash"}
FILE_EDIT_TOOL_NAMES = {"edit", "write"}


def load_tools(path: Path = TOOLS_PATH) -> list[dict[str, Any]]:
    """Return the exact tool schemas OpenCode sends to the model."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data["tools"])


def normalize_tool_call(tool_call: dict[str, Any]) -> tuple[str, dict[str, Any] | None, str]:
    """Return (canonical_name, args or None, error). Accepts OpenAI, Ollama and legacy harness shapes."""
    fn = tool_call.get("function") if isinstance(tool_call.get("function"), dict) else tool_call
    name = str(fn.get("name", "")).strip().lower()
    name = _NAME_ALIASES.get(name, name)
    raw = fn.get("arguments", {})
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            return name, None, "Invalid JSON arguments"
    if not isinstance(raw, dict):
        return name, None, "Tool arguments must be an object"
    args = {_ARG_ALIASES.get(k, k): v for k, v in raw.items()}
    return name, args, ""


def shell_command_of(tool_call: dict[str, Any]) -> str:
    """Whitespace-normalised shell command of a tool call, or '' if it is not a shell call."""
    name, args, _ = normalize_tool_call(tool_call)
    if name != "shell" or not args:
        return ""
    return " ".join(str(args.get("command", "")).split())


def sandbox_argv(workspace: Path, command: str) -> list[str]:
    """bwrap argv: read-only host, writable workspace, empty /tmp and $HOME, no network."""
    home = Path.home()
    ws = str(workspace.resolve())
    argv = [
        "bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
        "--tmpfs", "/tmp", "--bind", ws, ws, "--tmpfs", str(home),
    ]
    for keep in (home / ".nvm", DEP_CACHE):
        if keep.is_dir():
            argv += ["--ro-bind", str(keep), str(keep)]
    argv += ["--unshare-net", "--unshare-pid", "--die-with-parent", "--chdir", ws, "bash", "-c", command]
    return argv


def macos_sandbox_argv(workspace: Path, command: str) -> list[str]:
    """sandbox-exec argv for macOS: no network, writes only in the workspace, $HOME unreadable outside it."""
    ws, home = str(workspace.resolve()), str(Path.home())
    policy = (
        '(version 1)(allow default)(deny network*)(deny file-write*)'
        f'(allow file-write* (subpath {json.dumps(ws)}) (literal "/dev/null"))'
        f'(deny file-read-data (subpath {json.dumps(home)}))(allow file-read* (subpath {json.dumps(ws)}))'
    )
    return ["sandbox-exec", "-p", policy, "bash", "-c", f"cd {shlex.quote(ws)} && {command}"]


def sandbox_available() -> bool:
    return shutil.which("sandbox-exec" if sys.platform == "darwin" else "bwrap") is not None


def run_in_workspace(workspace: Path, command: str, *, timeout_sec: int = 120, sandbox: bool = True) -> tuple[int, str]:
    """Run a model-written or Verify command inside the workspace, sandboxed when bwrap exists."""
    if sandbox:
        if not sandbox_available():
            raise RuntimeError("bwrap (Linux) or sandbox-exec (macOS) not found: refusing to run model-written commands unsandboxed")
        build = macos_sandbox_argv if sys.platform == "darwin" else sandbox_argv
        return run_cmd(build(workspace, command), cwd=workspace, timeout_sec=timeout_sec, clean_env=True)
    return run_cmd(command, cwd=workspace, shell=True, timeout_sec=timeout_sec, clean_env=True)


def _safe_path(workspace: Path, raw: str) -> Path | None:
    target = (workspace / raw).resolve()
    root = workspace.resolve()
    return target if target == root or target.is_relative_to(root) else None


def _read(target: Path, rel: str, args: dict[str, Any]) -> str:
    if target.is_dir():
        entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir() if p.name != ".git")
        return "\n".join(entries)
    if not target.is_file():
        return f"File not found: {rel}"
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    offset = max(1, int(args.get("offset") or 1))  # OpenCode offsets are 1-based line numbers
    limit = int(args.get("limit") or 2000)
    chunk = lines[offset - 1 : offset - 1 + limit]
    return truncate_tool_output("\n".join(f"{offset + i}: {line}" for i, line in enumerate(chunk)))


def _edit(target: Path, rel: str, args: dict[str, Any]) -> tuple[str, bool]:
    old_s, new_s = args.get("oldString"), args.get("newString")
    if not isinstance(old_s, str) or not isinstance(new_s, str):
        return "Missing oldString or newString", True
    if old_s == new_s:
        return "oldString and newString must differ", False
    if old_s == "":
        if target.exists():
            return f"oldString is empty but {rel} already exists; use write or give oldString", False
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(new_s, encoding="utf-8")
        return f"Created {rel}", False
    if not target.is_file():
        return f"File not found: {rel}", False
    text = target.read_text(encoding="utf-8")
    count = text.count(old_s)
    if count == 0:
        return f"oldString not found in {rel}", False
    if count > 1 and not args.get("replaceAll"):
        return f"oldString matches {count} places in {rel}; add context or set replaceAll", False
    target.write_text(text.replace(old_s, new_s) if args.get("replaceAll") else text.replace(old_s, new_s, 1), encoding="utf-8")
    return f"Edited {rel}", False


def _glob(workspace: Path, args: dict[str, Any]) -> str:
    base = _safe_path(workspace, str(args.get("path") or ".")) or workspace
    pattern = str(args.get("pattern", ""))
    limit = int(args.get("limit") or 200)
    hits = [
        str(p.relative_to(workspace))
        for p in base.glob(pattern)
        if p.is_file() and ".git" not in p.parts and "node_modules" not in p.parts
    ]
    return "\n".join(sorted(hits)[:limit]) or "No files found"


def _grep(workspace: Path, args: dict[str, Any], sandbox: bool) -> str:
    pattern = str(args.get("pattern", ""))
    if not pattern:
        return "Missing pattern"
    base = str(args.get("path") or ".")
    if _safe_path(workspace, base) is None:
        return f"Path escapes workspace: {base}"
    flags = ["-rnI", "--exclude-dir=.git", "--exclude-dir=node_modules"]
    flags.append("-F" if args.get("literal") else "-E")
    if args.get("caseSensitive") is False:
        flags.append("-i")
    if args.get("include"):
        flags.append(f"--include={args['include']}")
    cmd = " ".join(["grep", *flags, "--", json.dumps(pattern), json.dumps(base)])
    code, out = run_in_workspace(workspace, cmd, timeout_sec=30, sandbox=sandbox)
    limit = int(args.get("limit") or 100)
    lines = out.splitlines()[:limit]
    return truncate_tool_output("\n".join(lines)) if code in (0, 1) and lines else "No matches"


def execute_tool_call(workspace: Path, tool_call: dict[str, Any], *, sandbox: bool = True) -> tuple[str, bool]:
    """Execute one OpenCode tool call; return (output, invalid_tool_call)."""
    name, args, err = normalize_tool_call(tool_call)
    if args is None:
        return err, True

    if name == "shell":
        cmd = args.get("command")
        if not isinstance(cmd, str) or not cmd.strip():
            return "Missing command", True
        workdir = args.get("workdir")
        if isinstance(workdir, str) and workdir.strip():
            if _safe_path(workspace, workdir) is None:
                return f"workdir escapes workspace: {workdir}", True
            cmd = f"cd {json.dumps(workdir)} && {cmd}"
        timeout = min(300, max(5, int(args.get("timeout") or 120000) // 1000))
        code, out = run_in_workspace(workspace, cmd, timeout_sec=timeout, sandbox=sandbox)
        return truncate_tool_output(f"exit_code={code}\n{out}"), False

    if name in {"read", "edit", "write"}:
        rel = args.get("path")
        if not isinstance(rel, str) or not rel.strip():
            return "Missing path", True
        target = _safe_path(workspace, rel)
        if target is None:
            return f"Path escapes workspace: {rel}", True
        if name == "read":
            return _read(target, rel, args), False
        if name == "write":
            content = args.get("content")
            if not isinstance(content, str):
                return "Missing content", True
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return f"Wrote {rel}", False
        return _edit(target, rel, args)

    if name == "glob":
        return _glob(workspace, args), False
    if name == "grep":
        return _grep(workspace, args, sandbox), False
    if name in {"question", "skill", "subagent", "webfetch", "websearch", "execute"}:
        return f"Tool `{name}` is not available in this non-interactive environment. Continue with the other tools.", False
    return f"Unknown tool: {name}", True


def git_changed_files(workspace: Path) -> list[str]:
    """Paths modified or untracked inside workspace, one per file."""
    code, out = run_cmd(["git", "status", "--porcelain", "-uall"], cwd=workspace)
    if code != 0:
        return []
    return [line[3:].strip().split(" -> ")[-1].replace("\\", "/") for line in out.splitlines() if len(line) >= 4]


def prepare_task_workspace(task: dict[str, Any], dest: Path) -> Path:
    """Disposable clone at the task's starting state, squashed to one commit with no history, remote or tags."""
    ws = disposable_clone(Path(task["source_path"]), dest, commit=task["base_commit"])
    if task.get("test_files") and task.get("fix_commit"):
        run_cmd(["git", "checkout", task["fix_commit"], "--", *task["test_files"]], cwd=ws)
    if task.get("revert_to_parent") and task.get("parent_commit"):
        parent = task["parent_commit"]
        for rel in task["revert_to_parent"]:
            exists, _ = run_cmd(["git", "cat-file", "-e", f"{parent}:{rel}"], cwd=ws)
            if exists == 0:
                run_cmd(["git", "checkout", parent, "--", rel], cwd=ws)
            else:
                run_cmd(["rm", "-f", rel], cwd=ws)
    for rel, content in task.get("mutated_files", {}).items():
        target = ws / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    run_cmd(["git", "remote", "remove", "origin"], cwd=ws)
    run_cmd(["git", "checkout", "--orphan", "eval_clean_base"], cwd=ws)
    run_cmd(["git", "add", "-A"], cwd=ws)
    run_cmd(["git", "-c", "user.email=eval@local", "-c", "user.name=Eval", "commit", "-q", "-m", "base"], cwd=ws)
    run_cmd(["git", "branch", "-M", "main"], cwd=ws)
    code, branches = run_cmd(["git", "for-each-ref", "--format=%(refname)", "refs/heads", "refs/remotes", "refs/tags"], cwd=ws)
    for ref in branches.splitlines():
        if ref.strip() and ref.strip() != "refs/heads/main":
            run_cmd(["git", "update-ref", "-d", ref.strip()], cwd=ws)
    run_cmd(["git", "reflog", "expire", "--expire=now", "--all"], cwd=ws)
    run_cmd(["git", "gc", "-q", "--prune=now"], cwd=ws)
    return ws


def history_is_clean(workspace: Path) -> bool:
    """True when the workspace holds exactly one commit and no remotes, so answers cannot be looked up."""
    _, count = run_cmd(["git", "rev-list", "--all", "--count"], cwd=workspace)
    _, remotes = run_cmd(["git", "remote"], cwd=workspace)
    return count.strip() == "1" and not remotes.strip()


__all__ = [
    "EXECUTABLE_TOOLS",
    "FILE_EDIT_TOOL_NAMES",
    "SHELL_TOOL_NAMES",
    "execute_tool_call",
    "git_changed_files",
    "history_is_clean",
    "load_tools",
    "normalize_tool_call",
    "prepare_task_workspace",
    "run_in_workspace",
    "sandbox_argv",
    "shell_command_of",
]
