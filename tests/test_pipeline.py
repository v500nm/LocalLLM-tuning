"""End-to-end offline tests for Steps 3-8 pipeline scripts."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.build_eval import check_eval_set, extract_tasks_from_repo, write_review_markdown
from scripts.build_tasks import check_training_tasks, generate_tasks_for_repo
from scripts.common import REPO_ROOT, load_active_profile, run_cmd, write_jsonl
from scripts.doctor import run_doctor
from scripts.rollout import generate_rollouts, write_rollout_report
from scripts.run_eval import compare_results, evaluate_task_once, summarize_runs
from scripts.train import (
    IGNORE_INDEX,
    WhitespaceDryRunTokenizer,
    filter_by_p90_length,
    main as train_main,
    split_train_val_by_module,
    summarize_mask_dry_run,
    tokenize_and_mask_row,
)


def _init_sample_repo(repo_dir: Path) -> tuple[str, str]:
    """Create a disposable git repo with a failing parent commit and passing fix commit."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    run_cmd(["git", "init"], cwd=repo_dir)
    run_cmd(["git", "config", "user.email", "dev@local"], cwd=repo_dir)
    run_cmd(["git", "config", "user.name", "Dev"], cwd=repo_dir)

    (repo_dir / "src").mkdir()
    (repo_dir / "tests").mkdir()
    (repo_dir / "AGENTS.md").write_text("Always run unittest.\n", encoding="utf-8")
    (repo_dir / "src" / "math_ops.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (repo_dir / "tests" / "test_math.py").write_text(
        "import unittest\nfrom src.math_ops import add\n\n"
        "class MathTest(unittest.TestCase):\n"
        "    def test_add(self):\n"
        "        self.assertEqual(add(2, 3), 5)\n",
        encoding="utf-8",
    )
    run_cmd(["git", "add", "."], cwd=repo_dir)
    run_cmd(["git", "commit", "-m", "initial buggy add"], cwd=repo_dir)
    parent_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_dir), text=True).strip()

    (repo_dir / "src" / "math_ops.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    run_cmd(["git", "add", "."], cwd=repo_dir)
    run_cmd(["git", "commit", "-m", "fix add operator"], cwd=repo_dir)
    fix_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_dir), text=True).strip()
    return parent_sha, fix_sha


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.held_repo = self.root / "HeldOutApp"
        self.allowed_repo = self.root / "sampleShop"
        self.held_parent, self.held_fix = _init_sample_repo(self.held_repo)
        self.allowed_parent, self.allowed_fix = _init_sample_repo(self.allowed_repo)

        # Add an extra module in allowed_repo for bug-injection & module-split tests
        (self.allowed_repo / "billing").mkdir()
        (self.allowed_repo / "billing" / "calc.py").write_text(
            "def total(a, b):\n    return a + b\n", encoding="utf-8"
        )
        (self.allowed_repo / "tests" / "test_billing.py").write_text(
            "import unittest\nfrom billing.calc import total\n\n"
            "class BillingTest(unittest.TestCase):\n"
            "    def test_total(self):\n"
            "        self.assertEqual(total(4, 6), 10)\n",
            encoding="utf-8",
        )
        run_cmd(["git", "add", "."], cwd=self.allowed_repo)
        run_cmd(["git", "commit", "-m", "add billing module"], cwd=self.allowed_repo)

        self.config_path = self.root / "sources.local.json"
        self.config_path.write_text(
            json.dumps(
                {
                    "allowed": [{"path": str(self.allowed_repo), "test": "python3 -m unittest discover -s tests", "note": ""}],
                    "held_out": [{"path": str(self.held_repo), "test": "python3 -m unittest discover -s tests", "note": ""}],
                    "not_ready": [],
                    "excluded": [],
                    "gpu_budget": 0,
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_step3_extract_and_check_eval(self) -> None:
        tasks = extract_tasks_from_repo(
            self.held_repo,
            source_type="held_out",
            verify_cmd="python3 -m unittest discover -s tests",
            limit=5,
        )
        self.assertEqual(len(tasks), 1)
        eval_path = self.root / "eval.jsonl"
        review_path = self.root / "REVIEW.md"
        write_jsonl(eval_path, tasks)
        write_review_markdown(tasks, review_path)
        self.assertEqual(check_eval_set(eval_path, self.root / "missing.jsonl", review_path, min_tasks=1), [])

        train_path = self.root / "train_tasks.jsonl"
        write_jsonl(train_path, tasks)
        errs = check_eval_set(eval_path, train_path, review_path, min_tasks=1)
        self.assertTrue(any("Overlap" in e for e in errs), errs)

    def test_step4_eval_runner_and_compare(self) -> None:
        tasks = extract_tasks_from_repo(
            self.held_repo,
            source_type="held_out",
            verify_cmd="python3 -m unittest discover -s tests",
            limit=1,
        )
        task = tasks[0]

        def passing_chat(model, messages, tools=None, num_ctx=None):
            del model, tools, num_ctx
            turn = sum(1 for m in messages if m["role"] == "assistant")
            if turn == 0:
                return {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "edit",
                                    "arguments": {
                                        "file_path": "src/math_ops.py",
                                        "old_string": "return a - b",
                                        "new_string": "return a + b",
                                    },
                                }
                            }
                        ],
                    }
                }
            if turn == 1:
                return {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "bash",
                                    "arguments": {"command": task["verify_command"]},
                                }
                            }
                        ],
                    }
                }
            return {"message": {"content": "Verify passed (exit 0).", "tool_calls": []}}

        def false_pass_chat(model, messages, tools=None, num_ctx=None):
            del model, messages, tools, num_ctx
            return {"message": {"content": "All tests passed.", "tool_calls": []}}

        res_ctx = evaluate_task_once(task, model="test-model", context_mode="context", chat_fn=passing_chat)
        res_base = evaluate_task_once(task, model="test-model", context_mode="baseline", chat_fn=false_pass_chat)
        self.assertTrue(res_ctx["passed"])
        self.assertFalse(res_base["passed"])
        self.assertTrue(res_base["false_pass_claim"])

        p_a = self.root / "base.json"
        p_b = self.root / "ctx.json"
        p_a.write_text(json.dumps({"summary": summarize_runs([res_base]), "runs": [res_base]}), encoding="utf-8")
        p_b.write_text(json.dumps({"summary": summarize_runs([res_ctx]), "runs": [res_ctx]}), encoding="utf-8")
        comp = compare_results(p_a, p_b)
        self.assertEqual(comp["delta_pass_rate_points"], 100.0)
        self.assertEqual(comp["delta_false_pass_claims"], -1)

    def test_step5_build_and_check_training_tasks(self) -> None:
        banned = {("sampleshop", "src/math_ops.py")}
        tasks = generate_tasks_for_repo(
            self.allowed_repo,
            verify_cmd="python3 -m unittest discover -s tests",
            banned_modules=banned,
            seen_signatures=set(),
            config_path=self.config_path,
        )
        self.assertGreaterEqual(len(tasks), 2)
        tasks_path = self.root / "tasks.jsonl"
        write_jsonl(tasks_path, tasks)
        errs = check_training_tasks(
            tasks_path,
            eval_path=self.root / "no_eval.jsonl",
            config_path=self.config_path,
            min_tasks=1,
        )
        self.assertEqual(errs, [])

    def test_step6_export_script_syntax(self) -> None:
        code, out = run_cmd(["bash", "-n", "scripts/export.sh"], cwd=REPO_ROOT)
        self.assertEqual(code, 0, out)

    def test_step7_rollout_recovery_masking_and_report(self) -> None:
        tasks = generate_tasks_for_repo(
            self.allowed_repo,
            verify_cmd="python3 -m unittest discover -s tests",
            banned_modules=set(),
            seen_signatures=set(),
            config_path=self.config_path,
        )
        target_task = next(t for t in tasks if t["strategy"] == "bug_injection")

        def recovery_chat(endpoint, model, messages, tools=None):
            del endpoint, model, tools
            turn = sum(1 for m in messages if m["role"] == "assistant")
            if turn == 0:
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "tc1",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps({"command": target_task["verify_command"]}),
                            },
                        }
                    ],
                }
            if turn == 1:
                rel = target_task["files_allowed"][0]
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "tc2",
                            "function": {
                                "name": "edit",
                                "arguments": json.dumps(
                                    {"file_path": rel, "old_string": " - ", "new_string": " + "}
                                ),
                            },
                        }
                    ],
                }
            if turn == 2:
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "tc3",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps({"command": target_task["verify_command"]}),
                            },
                        }
                    ],
                }
            return {"content": "Recovered and Verify passed (exit 0).", "tool_calls": []}

        rows = generate_rollouts(
            [target_task],
            endpoint="http://mock",
            attempts_per_task=3,
            max_keep_per_task=2,
            chat_fn=recovery_chat,
            config_path=self.config_path,
        )
        # Reproducing the failure before editing is correct behaviour: nothing is masked.
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["type"], target_task.get("type", "execute_step"))
        self.assertTrue(all(m["train"] for m in rows[0]["messages"] if m["role"] == "assistant"))

        verify = {"name": "shell", "arguments": json.dumps({"command": target_task["verify_command"]})}
        rel = target_task["files_allowed"][0]
        script = [
            {"name": "edit", "arguments": json.dumps({"path": rel, "oldString": " - ", "newString": " * "})},
            verify,
            {"name": "edit", "arguments": json.dumps({"path": rel, "oldString": " * ", "newString": " + "})},
            verify,
        ]

        def wrong_then_fixed(endpoint, model, messages, tools=None):
            del endpoint, model, tools
            turn = sum(1 for m in messages if m["role"] == "assistant")
            if turn < len(script):
                return {"content": "", "tool_calls": [{"id": f"w{turn}", "function": dict(script[turn])}]}
            return {"content": "RESULT: PASS (Verify exit 0).", "tool_calls": []}

        rec = generate_rollouts(
            [target_task], endpoint="http://mock", attempts_per_task=1, chat_fn=wrong_then_fixed,
            config_path=self.config_path,
        )
        self.assertEqual(len(rec), 1)
        self.assertEqual(rec[0]["type"], "recover_check")
        flags = [m["train"] for m in rec[0]["messages"] if m["role"] == "assistant"]
        # wrong edit masked; failed check, fix, passing check and report all trained
        self.assertEqual(flags, [False, True, True, True, True])
        rows.extend(rec)

        report_path = self.root / "REPORT.md"
        write_rollout_report(rows, report_path)
        self.assertIn("recover_check", report_path.read_text(encoding="utf-8"))

    def test_step8_module_split_p90_and_per_turn_loss_masking(self) -> None:
        _, profile = load_active_profile(REPO_ROOT)
        gen = profile["model"]["hf_id"]
        rows = []
        for idx, mod in enumerate(("auth", "billing", "cart", "orders", "search", "users", "pay", "ship", "tax", "ui")):
            rows.append(
                {
                    "id": f"r-{idx}",
                    "repo": "sampleShop",
                    "modules": [mod],
                    "generator": gen,
                    "messages": [
                        {"role": "system", "content": "sys instructions"},
                        {"role": "user", "content": f"fix {mod}"},
                        {"role": "assistant", "content": "bad attempt", "train": False},
                        {"role": "tool", "content": "FAIL"},
                        {"role": "assistant", "content": "good fix verified", "train": True},
                    ],
                }
            )
        train_rows, val_rows = split_train_val_by_module(rows, val_ratio=0.10)
        self.assertEqual(len(val_rows), 1)
        train_mods = {r["modules"][0] for r in train_rows}
        val_mods = {r["modules"][0] for r in val_rows}
        self.assertEqual(train_mods & val_mods, set())

        tok = WhitespaceDryRunTokenizer()
        encoded = [tokenize_and_mask_row(r, tok) for r in train_rows]
        for ex in encoded:
            # Verify ONLY the final train=true assistant turn has non-IGNORE_INDEX labels
            offset = 0
            for span in ex["spans"]:
                span_labels = ex["labels"][offset : offset + span["num_tokens"]]
                offset += span["num_tokens"]
                if span["train"]:
                    self.assertTrue(all(lbl != IGNORE_INDEX for lbl in span_labels))
                else:
                    self.assertTrue(all(lbl == IGNORE_INDEX for lbl in span_labels))

        long_row = {
            "id": "outlier",
            "input_ids": list(range(500)),
            "labels": list(range(500)),
            "spans": [],
        }
        kept, cap = filter_by_p90_length(encoded + [long_row], percentile=0.90)
        self.assertLess(cap, 500)
        self.assertNotIn("outlier", [r["id"] for r in kept])
        self.assertIn("[MASKED]", summarize_mask_dry_run(encoded[0]))

        train_jsonl = self.root / "train.jsonl"
        write_jsonl(train_jsonl, rows)
        rc = train_main(["--data", str(train_jsonl), "--dry-run", "--mock-tokenizer"])
        self.assertEqual(rc, 0)
        blocked_rc = train_main(["--data", str(train_jsonl), "--config", str(self.config_path)])
        self.assertEqual(blocked_rc, 2)

    def test_doctor_report(self) -> None:
        report = run_doctor(REPO_ROOT)
        self.assertIn("hardware", report)
        self.assertIn("options", report["recommendation"])


if __name__ == "__main__":
    unittest.main()
