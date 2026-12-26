"""Source allowlist guard backed by config/sources.local.json."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path, PurePath, PureWindowsPath
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "sources.local.json"
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:(?:[/\\]|$)")
_BLOCKED_SECTIONS = ("excluded", "held_out", "not_ready")


class SourceGuardError(PermissionError):
    """Raised when a path or repo is not explicitly allowed."""


def load_sources(config_path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Load and return the source configuration dictionary."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Source config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Source config must be a JSON object: {path}")
    return data


def _is_windows_drive_path(raw: str) -> bool:
    return bool(_WIN_DRIVE_RE.match(raw))


def _normalize_windows_path(raw: str) -> PureWindowsPath:
    """Normalize a Windows drive path on POSIX without resolving against CWD."""
    cleaned = raw.replace("\\", "/")
    parts: list[str] = []
    drive = cleaned[:2].lower()
    rest = cleaned[2:].lstrip("/")
    for part in rest.split("/"):
        if not part or part == ".":
            continue
        if part == "..":
            if parts:
                parts.pop()
            continue
        parts.append(part)
    normalized = f"{drive}/" + "/".join(parts) if parts else f"{drive}/"
    return PureWindowsPath(normalized)


def resolve_source_path(path: str | os.PathLike[str]) -> PurePath:
    """Resolve symlinks for native paths or normalize Windows drive paths on POSIX."""
    raw = os.fspath(path)
    if os.name != "nt" and _is_windows_drive_path(raw):
        return _normalize_windows_path(raw)
    return Path(os.path.realpath(raw))


def _is_within(candidate: PurePath, root: PurePath) -> bool:
    """Return True when candidate is root itself or inside root."""
    if type(candidate) is not type(root):
        return False
    return candidate.is_relative_to(root)


def _iter_section_paths(sources: dict[str, Any], section: str) -> list[PurePath]:
    entries = sources.get(section, [])
    if not isinstance(entries, list):
        raise ValueError(f"Section '{section}' must be a list")
    paths: list[PurePath] = []
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("path"):
            raise ValueError(f"Invalid entry in '{section}': {entry!r}")
        paths.append(resolve_source_path(entry["path"]))
    return paths


def check_path(
    path: str | os.PathLike[str],
    config_path: str | os.PathLike[str] | None = None,
) -> PurePath:
    """Verify that path resolves inside an allowed folder and not a blocked folder."""
    resolved = resolve_source_path(path)
    sources = load_sources(config_path)

    for section in _BLOCKED_SECTIONS:
        for blocked in _iter_section_paths(sources, section):
            if _is_within(resolved, blocked):
                raise SourceGuardError(
                    f"Path '{path}' (resolved: '{resolved}') is in {section} source '{blocked}'"
                )

    for allowed in _iter_section_paths(sources, "allowed"):
        if _is_within(resolved, allowed):
            return resolved

    raise SourceGuardError(
        f"Path '{path}' (resolved: '{resolved}') is not in any allowed source folder"
    )


def repo_names_in_section(
    section: str,
    config_path: str | os.PathLike[str] | None = None,
) -> set[str]:
    """Return lowercased folder names configured under a sources section."""
    sources = load_sources(config_path)
    return {p.name.lower() for p in _iter_section_paths(sources, section) if p.name}
