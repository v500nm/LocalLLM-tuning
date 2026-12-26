"""Unit tests for scripts/session_context.py (25% milestones, role files, auto-rollover)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import session_context as sc


class _FakeProc:
    """Minimal Popen double for testing _monitor_process_context and session loops."""

    def __init__(self, polls_before_exit: list[int | None], returncode: int = 0) -> None:
        self._polls = list(polls_before_exit)
        self.returncode = returncode
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        if self.terminated or self.killed:
            return self.returncode
        if self._polls:
            return self._polls.pop(0)
        return self.returncode

    def send_signal(self, _sig: int) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        return self.returncode

    def kill(self) -> None:
        self.killed = True


class SessionContextTests(unittest.TestCase):
    def test_checkpoint_creates_folder_and_preserves_model_notes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "PLAN.md").write_text(
                "### Step 1: First\n- **Status:** done\n\n### Step 2: Second\n- **Status:** todo\n",
                encoding="utf-8",
            )
            (root / "HANDOFF.md").write_text("# Handoff\n- Current: Step 2\n", encoding="utf-8")

            paths = sc.write_session_context_checkpoint(
                root,
                tier="planner",
                alias="qwen3.6-35b-a3b",
                session_num=1,
                milestone_pct=25,
                used_tokens=20480,
                n_ctx=81920,
                reason="25% context milestone",
            )
            self.assertTrue((root / "session_context").is_dir())
            self.assertTrue(paths["latest"].is_file())
            self.assertTrue(paths["role"].is_file())
            self.assertEqual(paths["role"].name, "planner.md")
            self.assertEqual(paths["session"].name, "session-001.md")

            # Simulate planner model updating its own notes above ## Auto-Checkpoint
            custom_notes = (
                "# Planner Session Context\n\n"
                "## Session Notes (Model-Managed)\n"
                "- **Goal:** Keep auth refactor backward compatible\n"
                "- **Next Step:** Hand off Step 2 to executor\n"
            )
            paths["role"].write_text(
                custom_notes + "\n\n## Auto-Checkpoint\n- old metadata\n",
                encoding="utf-8",
            )

            # Now executor hits 50% milestone
            sc.write_session_context_checkpoint(
                root,
                tier="executor",
                alias="qwen3-coder-30b",
                session_num=1,
                milestone_pct=50,
                used_tokens=20480,
                n_ctx=40960,
                reason="50% context milestone",
            )

            # Planner notes must still be intact, and latest.md must include both roles
            planner_text = (root / "session_context" / "planner.md").read_text(encoding="utf-8")
            self.assertIn("Keep auth refactor backward compatible", planner_text)

            latest_text = (root / "session_context" / "latest.md").read_text(encoding="utf-8")
            self.assertIn("Keep auth refactor backward compatible", latest_text)
            self.assertIn("Executor Context", latest_text)
            self.assertIn("Step 2: Second", latest_text)
            self.assertIn("Current: Step 2", latest_text)

    def test_monitor_writes_25_50_75_milestones_and_rolls_over(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc = _FakeProc([None, None, None, None, None])
            usage_seq = iter([
                (10240, 40960, 25.0),
                (20480, 40960, 50.0),
                (30720, 40960, 75.0),
                (35000, 40960, 85.4),
            ])

            rolled_over = sc._monitor_process_context(
                proc,  # type: ignore[arg-type]
                project_dir=root,
                tier="executor",
                alias="qwen3-coder-30b",
                session_num=1,
                host="127.0.0.1",
                port=8080,
                rollover_pct=85,
                poll_interval=0.0,
                usage_fn=lambda _h, _p: next(usage_seq, (35000, 40960, 85.4)),
            )
            self.assertTrue(rolled_over)
            self.assertTrue(proc.terminated)

            session_log = (root / "session_context" / "session-001.md").read_text(encoding="utf-8")
            self.assertIn("25% context milestone", session_log)
            self.assertIn("50% context milestone", session_log)
            self.assertIn("75% context milestone", session_log)
            self.assertIn("context full rollover", session_log)

            latest = (root / "session_context" / "latest.md").read_text(encoding="utf-8")
            self.assertIn("**Auto-Serve Rollover:** yes", latest)
            self.assertEqual(sc.next_session_number(root / "session_context"), 2)

    def test_interactive_rollover_autoserves_latest_to_new_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            launched_cmds: list[list[str]] = []

            def fake_popen(cmd: list[str], cwd: str | None = None) -> _FakeProc:
                launched_cmds.append(cmd)
                # First session stays alive until killed by rollover; second exits immediately
                if len(launched_cmds) == 1:
                    return _FakeProc([None, None])
                return _FakeProc([0], returncode=0)

            usage_calls = 0

            def fake_usage(_h: str, _p: int) -> tuple[int, int, float]:
                nonlocal usage_calls
                usage_calls += 1
                if usage_calls == 1:
                    return (70000, 81920, 85.5)
                return (1000, 81920, 1.2)

            with (
                mock.patch.object(sc.subprocess, "Popen", side_effect=fake_popen),
                mock.patch.object(sc, "query_slot_usage", side_effect=fake_usage),
            ):
                rc = sc.run_interactive_session(
                    root,
                    tier="planner",
                    alias="qwen3.6-35b-a3b",
                    host="127.0.0.1",
                    port=8080,
                    opencode_args=[],
                    rollover_pct=85,
                    max_sessions=3,
                    poll_interval=0.0,
                )

            self.assertEqual(rc, 0)
            self.assertEqual(len(launched_cmds), 2)
            self.assertEqual(launched_cmds[0], ["opencode"])
            self.assertIn("--prompt", launched_cmds[1])
            prompt_arg = launched_cmds[1][launched_cmds[1].index("--prompt") + 1]
            self.assertIn("session_context/latest.md", prompt_arg)
            self.assertIn("session_context/planner.md", prompt_arg)
            self.assertTrue((root / "session_context" / "session-001.md").is_file())
            self.assertTrue((root / "session_context" / "session-002.md").is_file())

    def test_loop_mode_supports_custom_prompt_without_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            launched_cmds: list[list[str]] = []

            def fake_popen(cmd: list[str], cwd: str | None = None) -> _FakeProc:
                launched_cmds.append(cmd)
                return _FakeProc([0], returncode=0)

            with (
                mock.patch.object(sc.subprocess, "Popen", side_effect=fake_popen),
                mock.patch.object(sc, "query_slot_usage", return_value=(2000, 81920, 2.4)),
            ):
                rc = sc.run_loop_session(
                    root,
                    tier="planner",
                    alias="qwen3.6-35b-a3b",
                    host="127.0.0.1",
                    port=8080,
                    poll_interval=0.0,
                    custom_prompt="Design auth migration plan",
                )

            self.assertEqual(rc, 0)
            self.assertEqual(len(launched_cmds), 1)
            self.assertIn("Design auth migration plan", launched_cmds[0][-1])
            self.assertTrue((root / "session_context" / "latest.md").is_file())


if __name__ == "__main__":
    unittest.main()
