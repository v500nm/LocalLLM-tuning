"""Unit tests for scripts/guard.py."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from scripts.guard import DEFAULT_CONFIG_PATH, SourceGuardError, check_path


class GuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.allowed_dir = self.root / "allowed_repo"
        self.allowed_sibling = self.root / "allowed_repo_extra"
        self.excluded_dir = self.root / "excluded_repo"
        self.held_out_dir = self.root / "held_out_repo"
        self.not_ready_dir = self.root / "not_ready_repo"
        self.unknown_dir = self.root / "unknown_repo"
        self.nested_excluded = self.allowed_dir / "vendor_secret"

        for d in (
            self.allowed_dir,
            self.allowed_sibling,
            self.excluded_dir,
            self.held_out_dir,
            self.not_ready_dir,
            self.unknown_dir,
            self.nested_excluded,
        ):
            d.mkdir(parents=True, exist_ok=True)

        (self.allowed_dir / "app.py").write_text("print('ok')\n", encoding="utf-8")
        (self.excluded_dir / "secret.txt").write_text("secret\n", encoding="utf-8")
        (self.unknown_dir / "other.py").write_text("x = 1\n", encoding="utf-8")

        self.config_path = self.root / "sources.local.json"
        self.config_path.write_text(
            json.dumps(
                {
                    "allowed": [{"path": str(self.allowed_dir), "test": "pytest", "note": ""}],
                    "held_out": [{"path": str(self.held_out_dir), "test": "pytest", "note": ""}],
                    "not_ready": [{"path": str(self.not_ready_dir), "note": ""}],
                    "excluded": [
                        {"path": str(self.excluded_dir), "reason": "client"},
                        {"path": str(self.nested_excluded), "reason": "nested client"},
                    ],
                    "gpu_budget": 0,
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_allows_explicitly_allowed_file(self) -> None:
        target = self.allowed_dir / "app.py"
        resolved = check_path(target, config_path=self.config_path)
        self.assertEqual(resolved, target.resolve())

    def test_rejects_excluded_path(self) -> None:
        with self.assertRaises(SourceGuardError):
            check_path(self.excluded_dir / "secret.txt", config_path=self.config_path)

    def test_rejects_nested_excluded_inside_allowed(self) -> None:
        with self.assertRaises(SourceGuardError):
            check_path(self.nested_excluded / "dump.sql", config_path=self.config_path)

    def test_rejects_held_out_and_not_ready_paths(self) -> None:
        with self.assertRaises(SourceGuardError):
            check_path(self.held_out_dir / "index.ts", config_path=self.config_path)
        with self.assertRaises(SourceGuardError):
            check_path(self.not_ready_dir / "main.py", config_path=self.config_path)

    def test_rejects_unknown_path_and_prefix_sibling(self) -> None:
        with self.assertRaises(SourceGuardError):
            check_path(self.unknown_dir / "other.py", config_path=self.config_path)
        with self.assertRaises(SourceGuardError):
            check_path(self.allowed_sibling / "file.py", config_path=self.config_path)

    def test_rejects_symlink_into_excluded_and_unknown_paths(self) -> None:
        link_to_excluded = self.allowed_dir / "sneaky_link"
        link_to_unknown = self.allowed_dir / "unknown_link"
        try:
            os.symlink(self.excluded_dir / "secret.txt", link_to_excluded)
            os.symlink(self.unknown_dir / "other.py", link_to_unknown)
        except OSError as exc:
            self.skipTest(f"symlinks unsupported in environment: {exc}")

        with self.assertRaises(SourceGuardError):
            check_path(link_to_excluded, config_path=self.config_path)
        with self.assertRaises(SourceGuardError):
            check_path(link_to_unknown, config_path=self.config_path)

    def test_real_sources_config_guards_configured_paths(self) -> None:
        if not DEFAULT_CONFIG_PATH.is_file():
            self.skipTest("config/sources.local.json not present")
        data = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        if data.get("allowed"):
            allowed_sample = Path(data["allowed"][0]["path"]) / "src" / "app.ts"
            check_path(allowed_sample)
        for section in ("excluded", "held_out", "not_ready"):
            if data.get(section):
                blocked_sample = Path(data[section][0]["path"]) / "secret.ts"
                with self.assertRaises(SourceGuardError):
                    check_path(blocked_sample)


if __name__ == "__main__":
    unittest.main()
