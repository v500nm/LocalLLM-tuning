import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import speed_guard as g  # noqa: E402


def line(minute: int, sec: int, tps: float) -> str:
    return f"{minute}.{sec:02d}.000.000 I slot print_timing: id  0 | task 1 | n_gen = 10, tg = {tps} t/s, tg_3s = {tps:6.2f} t/s"


class SpeedGuardTests(unittest.TestCase):
    def test_slow_window_detected(self):
        lines = [line(400 + i // 20, (i * 3) % 60, 3.6) for i in range(100)]
        newest = 400 * 60 + 99 * 3
        speeds = g.recent_speeds(lines, newest + 5)
        self.assertTrue(g.is_slow(speeds))

    def test_normal_speed_not_slow(self):
        lines = [line(10 + i // 20, (i * 3) % 60, 22.0) for i in range(100)]
        self.assertFalse(g.is_slow(g.recent_speeds(lines, 10 * 60 + 99 * 3 + 5)))

    def test_short_dip_not_slow(self):
        lines = [line(10, s, 22.0) for s in range(0, 57, 3)] + [line(11, s, 4.0) for s in range(0, 15, 3)]
        self.assertFalse(g.is_slow(g.recent_speeds(lines, 11 * 60 + 20)))

    def test_old_samples_ignored_when_idle(self):
        lines = [line(100, (i * 3) % 60, 3.0) for i in range(30)]
        self.assertEqual(g.recent_speeds(lines, 100 * 60 + 600), [])

    def test_probe_reads_llama_timings(self):
        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                body = json.dumps({"timings": {"predicted_per_second": 21.5}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            self.assertEqual(g.probe(srv.server_address[1]), 21.5)
        finally:
            srv.shutdown()


if __name__ == "__main__":
    unittest.main()
