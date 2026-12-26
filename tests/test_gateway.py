"""Model switching, usage logging and access rules of the gateway, against fake model servers."""

from __future__ import annotations

import http.client
import json
import sqlite3
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from scripts import gateway


class FakeModel(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        time.sleep(self.server.delay)
        usage = {"usage": {"prompt_tokens": 100, "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 60}},
                 "timings": {"predicted_per_second": 21.04}}
        if req.get("stream"):
            assert req["stream_options"]["include_usage"]
            out = "".join(f"data: {json.dumps(c)}\n\n" for c in ({"choices": [{"delta": {"content": self.server.alias}}]}, usage)) + "data: [DONE]\n\n"
            ctype = "text/event-stream"
        else:
            out, ctype = json.dumps({"served_by": self.server.alias, **usage}), "application/json"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(out.encode())


class GatewayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.servers = {a: self.serve(FakeModel, alias=a, delay=0.0) for a in ("big", "small")}
        self.loaded, self.starts = {"alias": "big"}, []

        def state(models=None):
            a = self.loaded["alias"]
            return {"alias": a, "ctx": 1, "port": self.servers[a].server_port} if a else None

        def start(model):
            self.starts.append(model["alias"])
            if model["alias"] == "broken":
                raise RuntimeError("no memory")
            self.loaded["alias"] = model["alias"]
            return state()
        models = [{"alias": a, "label": a, "ctx": 1} for a in ("big", "small", "broken")]
        self.gate = self.serve(gateway.Handler)
        for name, value in {"GATE_DIR": self.root, "USAGE": self.root / "usage.jsonl", "STATE": self.root / "state.json", "backend_state": state,
                            "start_backend": start, "configured_models": lambda: models, "benchmark_on": lambda port: False,
                            "SWITCHER": gateway.Switcher(), "PORT": self.gate.server_port, "OPENCODE_DB": self.root / "none.db"}.items():
            p = mock.patch.object(gateway, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(time.sleep, 0.15)  # let the last record land in the temporary folder, not the real log

    def serve(self, handler, **attrs):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        for k, v in attrs.items():
            setattr(srv, k, v)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return srv

    def post(self, body, path="/v1/chat/completions", **headers):
        con = http.client.HTTPConnection("127.0.0.1", self.gate.server_port, timeout=20)
        con.request("POST", path, json.dumps(body), {"Content-Type": "application/json", **headers})
        r = con.getresponse()
        out = r.status, r.read().decode()
        con.close()
        return out

    def log(self):
        time.sleep(0.1)  # the record is written just after the reply
        return gateway.read_usage()

    def test_switches_model_inside_one_session(self):
        for model in ("big", "small", "small", "big"):
            status, text = self.post({"model": model}, **{"x-opencode-session-id": "ses_1"})
            self.assertEqual((status, json.loads(text)["served_by"]), (200, model))
        self.assertEqual(self.starts, ["small", "big"])
        reqs = [r for r in self.log() if r["event"] == "request"]
        self.assertEqual({r["session"] for r in reqs}, {"ses_1"})
        self.assertEqual((reqs[0]["input"], reqs[0]["cached"], reqs[0]["output"], reqs[0]["tps"]), (40, 60, 7, 21.0))
        self.assertEqual(json.loads((self.root / "state.json").read_text())["alias"], "big")

    def test_streams_and_counts_tokens_without_logging_text(self):
        status, text = self.post({"model": "big", "stream": True, "messages": [{"role": "user", "content": "SECRET"}]})
        self.assertEqual(status, 200)
        self.assertTrue(text.endswith("data: [DONE]\n\n"))
        self.assertEqual(self.log()[-1]["output"], 7)
        self.assertNotIn("SECRET", (self.root / "usage.jsonl").read_text())

    def test_switch_waits_for_running_answers(self):
        self.servers["big"].delay = 0.6
        results = []
        slow = threading.Thread(target=lambda: results.append(json.loads(self.post({"model": "big"})[1])["served_by"]))
        slow.start()
        time.sleep(0.2)
        t0 = time.time()
        self.assertEqual(json.loads(self.post({"model": "small"})[1])["served_by"], "small")
        self.assertGreater(time.time() - t0, 0.3)
        slow.join()
        self.assertEqual(results, ["big"])

    def test_failures_do_not_lock_the_gateway(self):
        self.assertEqual(self.post({"model": "broken"})[0], 503)
        self.assertEqual(self.post({"model": "nope"})[0], 503)
        with mock.patch.object(gateway, "benchmark_on", lambda port: True):
            self.assertIn("benchmark", self.post({"model": "small"}, "/api/switch")[1])
        self.assertEqual(self.post({"model": "big"})[0], 200)

    def test_other_websites_are_refused(self):
        self.assertEqual(self.post({"model": "big"}, Origin="https://evil.example")[0], 403)
        self.assertEqual(self.post({"model": "big"}, Host="evil.example")[0], 403)

    def test_stats_join_history_without_double_counting(self):
        db = self.root / "oc.db"
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE session_v2 (id, parent_id, title, directory, time_created, time_updated)")
        con.execute("CREATE TABLE session_message (session_id, type, time_created, data)")
        con.execute("INSERT INTO session_v2 VALUES ('ses_1', NULL, 'Fix login', '/x', 1000, 2000)")
        con.execute("INSERT INTO session_message VALUES ('ses_1', 'assistant', 1500, ?)", (json.dumps(
            {"model": {"id": "big"}, "tokens": {"input": 40, "output": 5, "reasoning": 2, "cache": {"read": 60}}}),))
        con.commit()
        con.close()
        self.post({"model": "big"}, **{"x-opencode-session-id": "ses_1"})
        self.post({"model": "big"})  # another client, not in OpenCode's history
        self.log()
        s = gateway.stats(db)
        self.assertEqual([(c["input"], c["cached"], c["output"]) for c in s["calls"]], [(40, 60, 7), (40, 60, 7)])
        self.assertEqual((s["sessions"][0]["title"], s["sessions"][0]["output"], s["sessions"][0]["models"]), ("Fix login", 7, ["big"]))


if __name__ == "__main__":
    unittest.main()
