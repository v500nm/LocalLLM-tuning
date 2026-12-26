"""Hardware matching, approval, downloads and safety rules of the unattended setup."""

from __future__ import annotations

import contextlib
import hashlib
import http.server
import io
import json
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from scripts import autosetup, serve, share
from scripts.doctor import load_catalogue, recommend_setup

CAT = load_catalogue()


def hw(**kw):
    base = {"os": "Linux", "arch": "x86_64", "wsl": False, "laptop": True, "cpu_name": "Test CPU", "cpu_threads": 12, "cpu_cores": 8,
            "ram_gb": 30.5, "gpu_name": "Test GPU", "gpu_backend": "cuda", "gpu_driver": 580, "vram_mb": 4096, "free_disk_gb": 500.0}
    return {**base, **kw}


NO_GPU = {"gpu_name": "none", "gpu_backend": "cpu", "gpu_driver": 0, "vram_mb": 0}
MAC = {"os": "Darwin", "arch": "arm64", "gpu_backend": "metal", "gpu_driver": 0}


class Recommend(unittest.TestCase):
    def best(self, **kw):
        best = recommend_setup(hw(**kw), CAT)["best"]
        return (best["profile"], best["mode"]) if best else None

    def test_each_hardware_class(self):
        self.assertEqual(self.best(), ("qwen3.6-35b-a3b", "hybrid"))
        self.assertEqual(self.best(vram_mb=24564), ("qwen3.6-35b-a3b", "gpu"))
        self.assertEqual(self.best(ram_gb=15.3, vram_mb=8188), ("qwen3.5-9b", "gpu"))
        self.assertEqual(self.best(ram_gb=15.3), ("qwen3.5-4b", "gpu"))
        self.assertEqual(self.best(ram_gb=15.3, **NO_GPU), ("qwen3.5-4b", "cpu"))
        self.assertEqual(self.best(ram_gb=7.5, **NO_GPU), ("qwen3.5-2b", "cpu"))
        self.assertEqual(self.best(ram_gb=32.0, vram_mb=24576, **MAC), ("qwen3.6-35b-a3b", "unified"))
        self.assertEqual(self.best(ram_gb=16.0, vram_mb=12288, **MAC), ("qwen3.5-9b", "unified"))
        self.assertIsNone(self.best(ram_gb=3.8, **NO_GPU))

    def test_catalogue_is_pinned_and_has_profiles(self):
        files = [m["file"] for m in CAT["models"]] + [f for b in CAT["engine"]["builds"].values() for f in b["files"]]
        for f in files + list(CAT["ollama"]["builds"].values()):
            self.assertRegex(f["sha256"], r"^[0-9a-f]{64}$")
            self.assertGreater(f["size"], 0)
            self.assertNotIn("/main/", f["url"])
        for m in CAT["models"]:
            self.assertTrue((autosetup.REPO_ROOT / "profiles" / f"{m['profile']}.json").is_file())

    def test_engine_choice(self):
        self.assertEqual(autosetup.engine_build(hw(), CAT), "linux-x64-cuda")
        self.assertEqual(autosetup.engine_build(hw(gpu_driver=470), CAT), "linux-x64-vulkan")
        self.assertEqual(autosetup.engine_build(hw(**NO_GPU), CAT), "linux-x64-cpu")
        self.assertEqual(autosetup.engine_build(hw(**MAC), CAT), "darwin-arm64-metal")

    def test_second_model_is_optional(self):
        self.assertEqual(autosetup.build_plan(hw(), CAT)["second"]["profile"], "qwen3.5-4b")
        self.assertIsNone(autosetup.build_plan(hw(), CAT, second=None)["second"])
        with self.assertRaises(autosetup.Blocked):
            autosetup.build_plan(hw(), CAT, second="qwen3.5-9b")

    def test_windows_is_sent_to_wsl(self):
        with self.assertRaisesRegex(autosetup.Blocked, "wsl --install"):
            autosetup.build_plan(hw(os="Windows", arch="AMD64"), CAT)


class Decisions(unittest.TestCase):
    def test_training_needs_gpu_and_repos(self):
        small = {"can_finetune_locally": False, "train_min_vram_gb": 80}
        big = {"can_finetune_locally": True, "train_min_vram_gb": 16}
        self.assertFalse(autosetup.training_outlook(small, "always", {"allowed": ["x"]})[0])
        self.assertFalse(autosetup.training_outlook(big, "auto", {"allowed": []})[0])
        self.assertFalse(autosetup.training_outlook(big, "never", {"allowed": ["x"]})[0])
        self.assertTrue(autosetup.training_outlook(big, "auto", {"allowed": ["x"]})[0])

    def test_thinking_choice(self):
        def bench(ron, roff, on_min=3.6, off_min=2.9):
            return {"n_repos_on": {"strict_pct": ron, "min_per_solved": on_min}, "n_repos_off": {"strict_pct": roff, "min_per_solved": off_min},
                    "n_algoml_on": {"strict_pct": 95.8, "min_per_solved": 1.3}, "n_algoml_off": {"strict_pct": 100, "min_per_solved": 0.6}}
        self.assertEqual(autosetup.choose_thinking(bench(90.0, 73.3), "n", 90), "on")
        self.assertEqual(autosetup.choose_thinking(bench(93.0, 91.0), "n", 90), "off")
        self.assertEqual(autosetup.choose_thinking(bench(60.0, 50.0), "n", 90), "on")

    def test_ship_gate(self):
        self.assertTrue(autosetup.ships({"repos": 70, "algoml": 95}, {"repos": 82, "algoml": 92}, 10))
        self.assertFalse(autosetup.ships({"repos": 70, "algoml": 95}, {"repos": 75, "algoml": 95}, 10))
        self.assertFalse(autosetup.ships({"repos": 70, "algoml": 95}, {"repos": 85, "algoml": 80}, 10))


class Sandboxed(unittest.TestCase):
    """Tests that write files: every path points into a temporary folder."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for target, value in {"MACHINE": self.root / "machine.json", "STATE": self.root / "state.json", "RUN_DIR": self.root,
                              "RUN_LOG": self.root / "run.log", "SOURCES": self.root / "sources.json"}.items():
            p = mock.patch.object(autosetup, target, value)
            p.start()
            self.addCleanup(p.stop)

    def call(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch.object(autosetup, "detect_hardware", return_value=hw()):
            code = autosetup.main(list(argv))
        return code, out.getvalue()

    def test_nothing_runs_without_the_matching_approval(self):
        with mock.patch.object(autosetup, "execute", return_value=0) as execute:
            self.assertEqual(self.call("run", "--foreground")[0], 2)
            code, text = self.call("propose", "--no-ollama")
            self.assertEqual(code, 0)
            self.assertIn("20.89 GB", text)
            plan = json.loads((self.root / "machine.json").read_text())["plan"]
            self.assertEqual(self.call("run", "--foreground")[0], 2)
            self.assertEqual(self.call("run", "--approve", "deadbeef", "--foreground")[0], 2)
            execute.assert_not_called()
            self.assertEqual(self.call("run", "--approve", plan["id"], "--foreground")[0], 0)
            self.assertEqual(self.call("run", "--foreground")[0], 0)  # resume
            self.call("propose", "--model", "qwen3.5-4b")  # a new plan needs a new approval
            self.assertEqual(self.call("run", "--foreground")[0], 2)
            self.assertEqual(execute.call_count, 2)

    def test_hook_speaks_on_a_new_machine_and_is_silent_when_done(self):
        with mock.patch.object(autosetup, "detect_hardware", return_value=hw()):
            self.assertIn("not set up on this machine", autosetup.hook_text())
        self.call("adopt")
        with mock.patch.object(autosetup, "detect_hardware", return_value=hw()):
            self.assertEqual(autosetup.hook_text(), "")
        with mock.patch.object(autosetup, "detect_hardware", return_value=hw(cpu_name="Another laptop")):
            self.assertIn("not set up on this machine", autosetup.hook_text())

    def test_stages_resume_after_a_failure(self):
        calls, fail = [], {"model"}
        run = autosetup.Run(autosetup.build_plan(hw(), CAT, ollama=False), hw(), CAT)

        def stage(name):
            def body():
                calls.append(name)
                if name in fail:
                    raise autosetup.Blocked("stop here")
            return body
        for name in autosetup.STAGES:
            setattr(run, name, stage(name))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(autosetup.execute(run), 1)
            self.assertIn("stop here", autosetup.status_text())
            fail.clear()
            self.assertEqual(autosetup.execute(run), 0)
        self.assertEqual(calls, ["preflight", "engine", "ollama", "model", *autosetup.STAGES[3:]])

    def test_download_resumes_verifies_and_never_overwrites(self):
        body = bytes(range(256)) * 5000
        ranges = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                rng = self.headers.get("Range")
                ranges.append(rng)
                start = int(rng[6:-1]) if rng else 0
                self.send_response(206 if rng else 200)
                self.send_header("Content-Length", str(len(body) - start))
                self.end_headers()
                self.wfile.write(body[start:])

            def log_message(self, *a):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        item = {"url": f"http://127.0.0.1:{srv.server_port}/f", "size": len(body), "sha256": hashlib.sha256(body).hexdigest()}
        dest = self.root / "m.gguf"
        (self.root / "m.gguf.part").write_bytes(body[:1000])
        with contextlib.redirect_stdout(io.StringIO()):
            autosetup.download(item, dest)
            self.assertEqual((dest.read_bytes(), ranges), (body, ["bytes=1000-"]))
            with self.assertRaisesRegex(autosetup.Blocked, "checksum"):
                autosetup.download({**item, "sha256": "0" * 64}, self.root / "bad.gguf")
            self.assertFalse((self.root / "bad.gguf").exists())
            dest.write_bytes(b"mine")
            with self.assertRaisesRegex(autosetup.Blocked, "not the expected file"):
                autosetup.download(item, dest)
            self.assertEqual(dest.read_bytes(), b"mine")

    def test_extract_flattens_archives(self):
        arcs = []
        for name in ("a", "b"):
            arc = self.root / f"{name}.tar.gz"
            with tarfile.open(arc, "w:gz") as tar:
                info = tarfile.TarInfo(f"top-{name}/{name}.bin")
                info.size = 1
                tar.addfile(info, io.BytesIO(b"x"))
            arcs.append(arc)
        autosetup.extract_flat(arcs, self.root / "engine")
        self.assertEqual(sorted(p.name for p in (self.root / "engine").iterdir()), ["a.bin", "b.bin"])

    def test_opencode_config_keeps_existing_settings(self):
        cfg = self.root / "opencode.json"
        cfg.write_text(json.dumps({"model": "other/x", "provider": {"other": {"a": 1}}}))
        serve.sync_opencode(cfg, "http://127.0.0.1:1", [{"alias": "m", "ctx": 1, "label": "M"}])
        data = json.loads(cfg.read_text())
        self.assertEqual((data["model"], data["provider"]["other"]), ("other/x", {"a": 1}))
        self.assertIn("m", data["provider"]["local-llm"]["models"])
        self.assertTrue((self.root / "opencode.json.before-local-llm").exists())

    def test_launch_uses_spare_vram_and_falls_back(self):
        def first(vram):
            machine = hw(vram_mb=vram)
            plan = autosetup.build_plan(machine, CAT, ollama=False)
            return autosetup.Run(plan, machine, CAT).launch_ladder(plan)
        self.assertEqual(first(4096)[0]["n_cpu_moe"], 40)
        self.assertLess(first(8188)[0]["n_cpu_moe"], 40)
        self.assertEqual((first(8188)[-1]["n_cpu_moe"], first(8188)[-1]["ctx"]), (40, 16384))

    def test_share_finds_private_terms(self):
        (self.root / "config").mkdir()
        (self.root / "config" / "sources.local.json").write_text(json.dumps({"allowed": [{"path": "D:/code/SecretApp"}], "gpu_budget": 0}))
        terms = share.private_terms(self.root, Path("/home/someuser"))
        out = self.root / "copy"
        out.mkdir()
        (out / "a.md").write_text("fine\nsee secretapp here\n/home/someuser/x\n")
        self.assertEqual([x.rsplit(":", 1)[0] for x in share.leaks(out, terms)], ["a.md:2", "a.md:3"])


if __name__ == "__main__":
    unittest.main()
