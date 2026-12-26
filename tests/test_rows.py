"""Unit tests for scripts/scrub.py and scripts/validate_rows.py."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from scripts.scrub import detect_secrets, scrub_row, scrub_text
from scripts.validate_rows import load_active_profile, validate_jsonl_file, validate_row


def _make_valid_row(repo: str = "sampleShop", generator: str | None = None) -> dict:
    if generator is None:
        generator = load_active_profile()["model"]["hf_id"]
    return {
        "id": "sampleShop-0001-s1",
        "repo": repo,
        "base_commit": "abc1234",
        "type": "execute_step",
        "generator": generator,
        "tools": [
            {"type": "function", "function": {"name": "edit_file"}},
            {"type": "function", "function": {"name": "bash"}},
        ],
        "messages": [
            {"role": "system", "content": "Execute one step."},
            {"role": "user", "content": "Fix helper in src/math.ts"},
            {
                "role": "assistant",
                "content": "",
                "train": True,
                "tool_calls": [
                    {
                        "id": "c1",
                        "function": {
                            "name": "edit_file",
                            "arguments": json.dumps(
                                {
                                    "path": "src/math.ts",
                                    "old_string": "return a - b;",
                                    "new_string": "return a + b;",
                                }
                            ),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "updated src/math.ts"},
            {
                "role": "assistant",
                "content": "",
                "train": True,
                "tool_calls": [
                    {
                        "id": "c2",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps({"command": "npx vitest run tests/math.test.ts"}),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c2", "content": "1 passed"},
            {"role": "assistant", "content": "Verify passed (exit 0).", "train": True},
        ],
        "verify": {"command": "npx vitest run tests/math.test.ts", "exit_code": 0},
        "files_allowed": ["src/math.ts"],
        "files_changed": ["src/math.ts"],
    }


class ScrubTests(unittest.TestCase):
    def test_detects_all_credential_types(self) -> None:
        jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc123def456"
        aws = "AKIA1234567890ABCDEF"
        gh = "ghp_1234567890abcdef1234567890abcdef1234"
        conn = "postgres://admin:supersecret@db.internal:5432/prod"
        pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIE...\n-----END RSA PRIVATE KEY-----"
        bearer = "Bearer very_secret_bearer_token_1234567890"

        self.assertIn("jwt", detect_secrets(jwt))
        self.assertIn("aws_key", detect_secrets(aws))
        self.assertIn("github_token", detect_secrets(gh))
        self.assertIn("connection_string", detect_secrets(conn))
        self.assertIn("private_key", detect_secrets(pem))
        self.assertIn("bearer_token", detect_secrets(bearer))

    def test_scrubs_personal_details_and_drops_credentials(self) -> None:
        text = "Contact alice@example.com or +1 415-555-0199 on 2026-12-23 for details."
        scrubbed = scrub_text(text)
        self.assertIn("<EMAIL>", scrubbed)
        self.assertIn("<PHONE>", scrubbed)
        self.assertIn("2026-12-23", scrubbed)
        self.assertNotIn("alice@example.com", scrubbed)
        self.assertNotIn("415-555-0199", scrubbed)

        clean_row = _make_valid_row()
        clean_row["messages"][1]["content"] = "User email is bob@company.org, phone +91 98765-43210"
        result = scrub_row(clean_row)
        self.assertIsNotNone(result)
        self.assertNotIn("bob@company.org", result["messages"][1]["content"])
        self.assertIn("<EMAIL>", result["messages"][1]["content"])
        self.assertIn("<PHONE>", result["messages"][1]["content"])

        secret_row = _make_valid_row()
        secret_row["messages"][3]["content"] = "OPENAI_KEY=sk-proj-1234567890abcdefghijklmnop"
        self.assertIsNone(scrub_row(secret_row))


class ValidateRowsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config_path = self.root / "sources.local.json"
        self.config_path.write_text(
            json.dumps(
                {
                    "allowed": [{"path": "/repos/sampleShop", "test": "npx vitest run", "note": ""}],
                    "held_out": [{"path": "/repos/HeldOutApp", "test": "npx vitest run", "note": ""}],
                    "not_ready": [],
                    "excluded": [{"path": "/repos/ClientApp", "reason": "client"}],
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _validate(self, row: dict) -> list[str]:
        return validate_row(row, config_path=self.config_path)

    def test_valid_row_passes(self) -> None:
        self.assertEqual(self._validate(_make_valid_row()), [])

    def test_rejects_edits_tests(self) -> None:
        row = _make_valid_row()
        row["files_allowed"].append("tests/math.test.ts")
        row["files_changed"].append("tests/math.test.ts")
        errs = self._validate(row)
        self.assertTrue(any("test" in e for e in errs), errs)

    def test_rejects_skips_tests(self) -> None:
        row = _make_valid_row()
        row["messages"][2]["tool_calls"][0]["function"]["arguments"] = json.dumps(
            {
                "path": "src/math.ts",
                "old_string": "it('works', () => {",
                "new_string": "it.skip('works', () => {",
            }
        )
        errs = self._validate(row)
        self.assertTrue(any("skips tests" in e for e in errs), errs)

    def test_rejects_weakens_assertions(self) -> None:
        row = _make_valid_row()
        row["messages"][2]["tool_calls"][0]["function"]["arguments"] = json.dumps(
            {
                "path": "src/math.ts",
                "old_string": "expect(sum(1, 2)).toBe(3);",
                "new_string": "expect(true).toBe(true);",
            }
        )
        errs = self._validate(row)
        self.assertTrue(any("weakens assertions" in e for e in errs), errs)

    def test_rejects_weakens_assertions_opencode_args(self) -> None:
        row = _make_valid_row()
        row["messages"][2]["tool_calls"][0]["function"]["arguments"] = json.dumps(
            {
                "path": "src/math.ts",
                "oldString": "expect(sum(1, 2)).toBe(3);\nexpect(sum(2, 2)).toBe(4);",
                "newString": "expect(sum(1, 2)).toBeDefined();",
            }
        )
        errs = self._validate(row)
        self.assertTrue(any("weakens assertions" in e for e in errs), errs)

    def test_rejects_touches_unlisted_file(self) -> None:
        row = _make_valid_row()
        row["files_changed"].append("src/extra.ts")
        errs = self._validate(row)
        self.assertTrue(any("unlisted file" in e for e in errs), errs)

    def test_rejects_claims_pass_without_running_verify(self) -> None:
        row = _make_valid_row()
        row["messages"] = [
            {"role": "system", "content": "Execute one step."},
            {"role": "user", "content": "Fix helper in src/math.ts"},
            {"role": "assistant", "content": "All tests passed (exit 0).", "train": True},
        ]
        errs = self._validate(row)
        self.assertTrue(any("without running Verify" in e for e in errs), errs)

    def test_rejects_contains_secret(self) -> None:
        row = _make_valid_row()
        row["messages"][3]["content"] = "token=ghp_1234567890abcdef1234567890abcdef1234"
        errs = self._validate(row)
        self.assertTrue(any("secret" in e for e in errs), errs)

    def test_rejects_unknown_or_proprietary_generator(self) -> None:
        for bad_gen in ("unknown", "auto/coding", "claude-opus-4-6", "gemini-2.5-pro", "other/model"):
            row = copy.deepcopy(_make_valid_row(generator=bad_gen))
            errs = self._validate(row)
            self.assertTrue(any("generator" in e for e in errs), (bad_gen, errs))

    def test_rejects_held_out_repo(self) -> None:
        row = _make_valid_row(repo="HeldOutApp")
        errs = self._validate(row)
        self.assertTrue(any("held_out" in e for e in errs), errs)

    def test_rejects_unmasked_user_or_tool_turn(self) -> None:
        row = _make_valid_row()
        row["messages"][1]["train"] = True
        errs = self._validate(row)
        self.assertTrue(any("train=true" in e for e in errs), errs)

    def test_jsonl_validator_cli_helper(self) -> None:
        jsonl_file = self.root / "train.jsonl"
        valid = _make_valid_row()
        bad = _make_valid_row(repo="HeldOutApp")
        jsonl_file.write_text(json.dumps(valid) + "\n" + json.dumps(bad) + "\n", encoding="utf-8")
        total, failures = validate_jsonl_file(jsonl_file, config_path=self.config_path)
        self.assertEqual(total, 2)
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0][0], 2)


if __name__ == "__main__":
    unittest.main()
