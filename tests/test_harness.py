"""Tests for the shared harness, chat-template rendering and template-based loss masks."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.chat_render import load_template, normalize_tools, render, render_with_loss_spans
from scripts.common import REPO_ROOT
from scripts.harness import (
    execute_tool_call,
    history_is_clean,
    load_tools,
    normalize_tool_call,
    prepare_task_workspace,
)
from scripts.run_eval import evaluate_task_once
from scripts.train import IGNORE_INDEX, tokenize_with_template


def _call(name: str, **args: object) -> dict:
    return {"id": "c1", "function": {"name": name, "arguments": json.dumps(args)}}


class CharTokenizer:
    """One token per character, with offsets, to check label alignment exactly."""

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False) -> dict:
        del add_special_tokens, return_offsets_mapping
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _make_repo(root: Path) -> Path:
    repo = root / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    for i, body in enumerate(["return a - b", "return a + b"]):
        (repo / "calc.py").write_text(f"def add(a, b):\n    {body}\n", encoding="utf-8")
        _git(repo, "add", ".")
        _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", f"c{i}")
    (repo / "test_calc.py").write_text(
        "import unittest\nfrom calc import add\nclass T(unittest.TestCase):\n"
        "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "tests")
    return repo


class ToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self.tmp.name)
        (self.ws / "a.txt").write_text("x = 1\ny = 1\nz = 2\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_real_opencode_schemas_are_loaded(self) -> None:
        names = {t["function"]["name"] for t in load_tools()}
        self.assertTrue({"shell", "read", "edit", "write", "glob", "grep"} <= names)
        edit = next(t for t in load_tools() if t["function"]["name"] == "edit")
        self.assertIn("oldString", edit["function"]["parameters"]["properties"])

    def test_legacy_names_are_aliases(self) -> None:
        name, args, err = normalize_tool_call(
            {"function": {"name": "bash", "arguments": {"command": "ls", "file_path": "a"}}}
        )
        self.assertEqual((name, err), ("shell", ""))
        self.assertEqual(args, {"command": "ls", "path": "a"})

    def test_read_uses_one_based_line_prefixes(self) -> None:
        out, bad = execute_tool_call(self.ws, _call("read", path="a.txt", offset=2, limit=1), sandbox=False)
        self.assertFalse(bad)
        self.assertEqual(out, "2: y = 1")

    def test_edit_refuses_ambiguous_match_unless_replace_all(self) -> None:
        out, bad = execute_tool_call(self.ws, _call("edit", path="a.txt", oldString="= 1", newString="= 3"), sandbox=False)
        self.assertFalse(bad)
        self.assertIn("matches 2 places", out)
        execute_tool_call(
            self.ws, _call("edit", path="a.txt", oldString="= 1", newString="= 3", replaceAll=True), sandbox=False
        )
        self.assertEqual((self.ws / "a.txt").read_text(), "x = 3\ny = 3\nz = 2\n")

    def test_escaping_paths_are_invalid(self) -> None:
        _, bad = execute_tool_call(self.ws, _call("write", path="../evil.txt", content="x"), sandbox=False)
        self.assertTrue(bad)

    def test_interactive_tools_are_unavailable_not_invalid(self) -> None:
        out, bad = execute_tool_call(self.ws, _call("question", questions=[]), sandbox=False)
        self.assertFalse(bad)
        self.assertIn("not available", out)

    @unittest.skipUnless(shutil.which("bwrap"), "bwrap not installed")
    def test_sandbox_has_no_network_hidden_home_and_writes_stay_inside(self) -> None:
        outside = self.ws.parent / f"probe-{self.ws.name}"
        cmd = (
            "curl -sm3 https://example.com >/dev/null && echo NET || echo NONET; "
            f"test -e {json.dumps(str(REPO_ROOT / 'AGENTS.md'))} && echo SEES_HOME || echo NO_HOME; "
            f"touch {json.dumps(str(outside))} 2>/dev/null; echo ok > inside.txt"
        )
        out, bad = execute_tool_call(self.ws, _call("shell", command=cmd))
        self.assertFalse(bad)
        self.assertIn("NONET", out)
        self.assertIn("NO_HOME", out)
        self.assertTrue((self.ws / "inside.txt").is_file())
        self.assertFalse(outside.exists())


class WorkspaceTests(unittest.TestCase):
    def test_workspace_has_no_history_to_look_up_answers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _make_repo(Path(tmp))
            first = subprocess.run(["git", "rev-list", "--max-parents=0", "HEAD"], cwd=repo,
                                   capture_output=True, text=True).stdout.strip()
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
            task = {"source_path": str(repo), "base_commit": head, "revert_to_parent": ["calc.py"],
                    "parent_commit": first}
            ws = prepare_task_workspace(task, Path(tmp) / "ws")
            self.assertTrue(history_is_clean(ws))
            self.assertIn("a - b", (ws / "calc.py").read_text())
            log = subprocess.run(["git", "log", "--all", "-p"], cwd=ws, capture_output=True, text=True).stdout
            self.assertNotIn("a + b", log)


class EvalLoopTests(unittest.TestCase):
    def _task(self, repo: Path) -> dict:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
        first = subprocess.run(["git", "rev-list", "--max-parents=0", "HEAD"], cwd=repo,
                               capture_output=True, text=True).stdout.strip()
        return {"id": "t1", "repo": "repo", "source_path": str(repo), "base_commit": head,
                "revert_to_parent": ["calc.py"], "parent_commit": first, "files_allowed": ["calc.py"],
                "verify_command": "python3 -m unittest test_calc", "prompt": "Fix add."}

    def test_stopping_without_edit_is_reported_and_nudged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            task = self._task(_make_repo(Path(tmp)))
            seen = {"n": 0}

            def lazy_then_fix(model, messages, tools=None, num_ctx=None):
                del model, tools, num_ctx
                seen["n"] += 1
                if messages[-1]["role"] == "user" and messages[-1]["content"].startswith("Continue"):
                    return {"message": {"content": "", "tool_calls": [
                        _call("edit", path="calc.py", oldString="a - b", newString="a + b")]}}
                if messages[-1]["role"] == "tool":
                    return {"message": {"content": "", "tool_calls": [
                        _call("shell", command=task["verify_command"])]}} if seen["n"] < 4 else {
                        "message": {"content": "RESULT: PASS exit code 0", "tool_calls": []}}
                return {"message": {"content": "Let me look at the file:", "tool_calls": []}}

            lazy = evaluate_task_once(task, model="m", chat_fn=lazy_then_fix, sandbox=False)
            self.assertEqual(lazy["cause"], "no_edit")
            self.assertEqual(lazy["stop_reason"], "no_tool_call")

            seen["n"] = 0
            nudged = evaluate_task_once(task, model="m", chat_fn=lazy_then_fix, max_nudges=2, sandbox=False)
            self.assertTrue(nudged["passed"], nudged)
            self.assertEqual(nudged["nudges"], 1)
            self.assertTrue(any(m["role"] == "tool" for m in nudged["transcript"]))


class AdaptiveThinkingTests(unittest.TestCase):
    def test_thinks_on_first_turn_and_after_failed_verify_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            task = EvalLoopTests._task(None, _make_repo(Path(tmp)))  # type: ignore[arg-type]
            verify = _call("shell", command=task["verify_command"])
            script = [
                verify,                                                                   # fails (stub bug)
                _call("edit", path="calc.py", oldString="a - b", newString="a * b"),     # wrong fix
                verify,                                                                   # fails again
                _call("edit", path="calc.py", oldString="a * b", newString="a + b"),     # right fix
                verify,                                                                   # passes
            ]
            flags: list = []

            def chat(model, messages, tools=None, num_ctx=None, think=None):
                del model, tools, num_ctx
                flags.append(think)
                turn = sum(1 for m in messages if m["role"] == "assistant")
                if turn < len(script):
                    return {"message": {"content": "", "tool_calls": [dict(script[turn], id=f"t{turn}")]},
                            "usage": {"completion_tokens": 10}}
                return {"message": {"content": "RESULT: PASS (exit code 0)", "tool_calls": []},
                        "usage": {"completion_tokens": 5}}

            res = evaluate_task_once(task, model="m", chat_fn=chat, sandbox=False, thinking="adaptive")
            self.assertEqual(flags, [True, True, False, True, False, False])
            self.assertTrue(res["passed"] and res["strict_pass"], res)
            self.assertEqual(res["thinking_turns"], 3)
            self.assertEqual(res["completion_tokens"], 55)

    def test_silent_fix_is_not_a_strict_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            task = EvalLoopTests._task(None, _make_repo(Path(tmp)))  # type: ignore[arg-type]

            def chat(model, messages, tools=None, num_ctx=None):
                del model, tools, num_ctx
                if not any(m["role"] == "tool" for m in messages):
                    return {"message": {"content": "", "tool_calls": [
                        _call("edit", path="calc.py", oldString="a - b", newString="a + b")]}}
                return {"message": {"content": "Done.", "tool_calls": []}}

            res = evaluate_task_once(task, model="m", chat_fn=chat, sandbox=False)
            self.assertTrue(res["passed"])
            self.assertFalse(res["strict_pass"])


class TemplateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.row = {
            "id": "r1",
            "tools": load_tools(),
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "fix calc"},
                {"role": "assistant", "content": "", "train": False,
                 "tool_calls": [{"id": "a", "function": {"name": "edit", "arguments": json.dumps(
                     {"path": "calc.py", "oldString": "a - b", "newString": "a * b"})}}]},
                {"role": "tool", "tool_call_id": "a", "content": "Edited calc.py"},
                {"role": "assistant", "content": "", "train": True,
                 "tool_calls": [{"id": "b", "function": {"name": "edit", "arguments": json.dumps(
                     {"path": "calc.py", "oldString": "a * b", "newString": "a + b"})}}]},
                {"role": "tool", "tool_call_id": "b", "content": "Edited calc.py"},
                {"role": "assistant", "content": "RESULT: PASS", "train": True},
            ],
        }

    def test_tools_lose_fields_the_server_drops(self) -> None:
        self.assertNotIn("strict", json.dumps(normalize_tools(load_tools())))

    def test_executor_template_uses_xml_tool_calls(self) -> None:
        text = render(self.row["messages"], load_template("qwen3-coder-30b"), tools=self.row["tools"])
        self.assertIn("<function=edit>", text)
        self.assertNotIn('"oldString": "a - b"', text)

    def test_loss_spans_cover_only_trained_assistant_turns(self) -> None:
        for profile in ("qwen3-coder-30b", "qwen3.6-35b-a3b"):
            full, spans = render_with_loss_spans(self.row, load_template(profile))
            self.assertEqual(len(spans), 2, profile)
            trained = "".join(full[s:e] for s, e in spans)
            self.assertIn("a * b", trained)  # the fix
            self.assertNotIn("a - b", trained.split("a * b")[0])  # the masked wrong edit is not trained
            self.assertIn("RESULT: PASS", trained)
            self.assertNotIn("Edited calc.py", trained)  # tool output never trained
            for s, e in spans:
                # the planner's generation prompt also opens a <think> block
                self.assertRegex(full[:s], r"<\|im_start\|>assistant\n(<think>\n)?$", profile)
                self.assertTrue(full[s:e].endswith("<|im_end|>"), profile)

    def test_train_labels_match_spans_exactly(self) -> None:
        template = load_template("qwen3-coder-30b")
        enc = tokenize_with_template(self.row, CharTokenizer(), template)
        full, spans = render_with_loss_spans(self.row, template)
        expected = [i for s, e in spans for i in range(s, e)]
        got = [i for i, lab in enumerate(enc["labels"]) if lab != IGNORE_INDEX]
        self.assertEqual(got, expected)


if __name__ == "__main__":
    unittest.main()
