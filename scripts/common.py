"""Shared profile, git clone, verify, and OpenCode harness helpers."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRUNCATE_CHARS = 8000

OPENCODE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command in the repository working directory.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file from the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Replace exact text in an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["file_path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Create or overwrite a file in the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["file_path", "content"],
            },
        },
    },
]

_FRONTMATTER_RE = re.compile(r"^---\s*\n.*?\n---\s*\n", re.DOTALL)


def load_active_profile(repo_root: Path = REPO_ROOT) -> tuple[str, dict[str, Any]]:
    """Return (profile_name, profile_dict) from config/active.json and profiles/."""
    active_path = repo_root / "config" / "active.json"
    with active_path.open("r", encoding="utf-8") as fh:
        active = json.load(fh)
    profile_name = active.get("profile")
    if not profile_name:
        raise ValueError("config/active.json missing 'profile'")
    profile_path = repo_root / "profiles" / f"{profile_name}.json"
    with profile_path.open("r", encoding="utf-8") as fh:
        return str(profile_name), json.load(fh)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts (empty list if file does not exist)."""
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows as UTF-8 JSONL, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def truncate_tool_output(text: str, max_chars: int = DEFAULT_TRUNCATE_CHARS) -> str:
    """Truncate long tool output preserving head and tail."""
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head - 40
    omitted = len(text) - head - tail
    return f"{text[:head]}\n... [{omitted} chars truncated] ...\n{text[-tail:]}"


def run_cmd(
    args: list[str] | str,
    cwd: Path,
    *,
    shell: bool = False,
    timeout_sec: int = 120,
    clean_env: bool = False,
) -> tuple[int, str]:
    """Run a subprocess in cwd and return (exit_code, combined_output)."""
    env = None
    if clean_env:
        env = {k: v for k, v in os.environ.items() if k in {"PATH", "HOME", "LANG", "LC_ALL", "TMPDIR"}}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["CI"] = "true"
        env["npm_config_yes"] = "false"
    try:
        proc = subprocess.run(
            args,
            cwd=str(cwd),
            shell=shell,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=env,
        )
        out = (proc.stdout or "") + (proc.stderr or "")
        return proc.returncode, out
    except subprocess.TimeoutExpired as exc:
        def _txt(val: Any) -> str:
            if isinstance(val, bytes):
                return val.decode("utf-8", errors="replace")
            return val or ""
        out = _txt(exc.stdout) + _txt(exc.stderr)
        return 124, f"{out}\n[timed out after {timeout_sec}s]"


def disposable_clone(
    source_repo: Path,
    dest_dir: Path,
    *,
    commit: str | None = None,
) -> Path:
    """Create a disposable local git clone without modifying the original repo."""
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    code, out = run_cmd(["git", "clone", "--no-hardlinks", str(source_repo), str(dest_dir)], cwd=source_repo.parent)
    if code != 0:
        raise RuntimeError(f"git clone failed for {source_repo}: {out}")
    if commit:
        code, out = run_cmd(["git", "checkout", "--force", commit], cwd=dest_dir)
        if code != 0:
            raise RuntimeError(f"git checkout {commit} failed in {dest_dir}: {out}")
    cached_modules = REPO_ROOT / "runs" / "dep_cache" / source_repo.name / "node_modules"
    if (dest_dir / "package.json").is_file() and cached_modules.is_dir() and not (dest_dir / "node_modules").exists():
        (dest_dir / "node_modules").symlink_to(cached_modules)
        exclude_file = dest_dir / ".git" / "info" / "exclude"
        if exclude_file.parent.is_dir():
            existing = exclude_file.read_text(encoding="utf-8") if exclude_file.is_file() else ""
            if "node_modules" not in existing.splitlines():
                exclude_file.write_text(existing + ("\n" if existing and not existing.endswith("\n") else "") + "node_modules\n", encoding="utf-8")
    return dest_dir


def strip_frontmatter(text: str) -> str:
    """Remove leading YAML frontmatter from a markdown file."""
    return _FRONTMATTER_RE.sub("", text, count=1).strip()


def build_executor_system_prompt(
    workspace: Path,
    *,
    with_context: bool = True,
    repo_root: Path = REPO_ROOT,
) -> str:
    """Build the executor system prompt, optionally including step-executor and repo rules."""
    if not with_context:
        return "You are a coding assistant. Use tools to complete the requested step."
    parts: list[str] = []
    executor_doc = repo_root / "kit" / "agents" / "step-executor.md"
    if executor_doc.is_file():
        parts.append(strip_frontmatter(executor_doc.read_text(encoding="utf-8")))
    for rules_name in ("AGENTS.md", "CLAUDE.md"):
        rules_file = workspace / rules_name
        if rules_file.is_file():
            content = rules_file.read_text(encoding="utf-8").strip()
            if content and len(content) <= 2000:
                parts.append(f"# Repo {rules_name}\n{content}")
    return "\n\n".join(parts) if parts else "Execute exactly one PLAN.md step and run Verify."
