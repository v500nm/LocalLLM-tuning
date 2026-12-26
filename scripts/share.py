"""Write a copy of this project that is safe to give to someone else.

Usage: python3 scripts/share.py [--out FOLDER]     (default: dist/local-llm-tuning)

Only the files listed here are copied, so results, transcripts, session notes, private repo lists and
personal documents stay out. The copy is refused if it still mentions this user, home folder or repos.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INCLUDE = [
    "AGENTS.md", "CLAUDE.md", "README.md", "COMMANDS.md", ".gitignore", ".claude/settings.json", ".claude/agents", ".claude/skills",
    ".agents", ".opencode/agents", ".opencode/commands", ".opencode/skills", "config/models.json", "config/active.json",
    "config/opencode_tools.json", "config/sources.example.json", "config/chat_templates", "eval/__init__.py", "eval/algo_ml",
    "kit", "profiles", "scripts", "tests",
]
SKIP = shutil.ignore_patterns("__pycache__", "*.local.json", "*.lock", "node_modules")


def private_terms(root: Path = REPO_ROOT, home: Path | None = None) -> set[str]:
    """Strings that must not leave this machine: home folder, user name and every configured repo."""
    home = home or Path.home()
    terms = {str(home), home.name}
    sources = root / "config" / "sources.local.json"
    if sources.is_file():
        for entries in json.loads(sources.read_text(encoding="utf-8")).values():
            for entry in entries if isinstance(entries, list) else []:
                if isinstance(entry, dict) and entry.get("path"):
                    terms |= {entry["path"], re.split(r"[\\/]", entry["path"].rstrip("/\\"))[-1]}
    return {t for t in terms if len(t) > 3}


def leaks(folder: Path, terms: set[str]) -> list[str]:
    found = []
    pattern = re.compile("|".join(rf"(?<!\w){re.escape(t)}(?!\w)" for t in sorted(terms, key=len, reverse=True)), re.IGNORECASE)
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        for n, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            hit = pattern.search(line)
            if hit:
                found.append(f"{path.relative_to(folder)}:{n}: {hit.group(0)}")
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "dist" / "local-llm-tuning")
    args = parser.parse_args(argv)
    if args.out.exists():
        print(f"BLOCKED: {args.out} already exists. Move it away or choose another --out.")
        return 2
    for rel in INCLUDE:
        src, dest = REPO_ROOT / rel, args.out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dest, ignore=SKIP)
        else:
            shutil.copyfile(src, dest)
    found = leaks(args.out, private_terms())
    if found:
        shutil.rmtree(args.out)
        print("BLOCKED: private details in files meant for sharing. Nothing was kept:\n  " + "\n  ".join(found))
        return 1
    print(f"Ready to share: {args.out} ({sum(1 for p in args.out.rglob('*') if p.is_file())} files, no private details found)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
