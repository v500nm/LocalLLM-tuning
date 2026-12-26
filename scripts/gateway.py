"""One local address for all your models: switch model mid-session, and see usage on a dashboard.

OpenCode talks to this gateway. Pick another model with /models and the gateway loads it, then answers
in the same session. Every request is logged with its token counts (never its text).

Usage: python3 scripts/gateway.py serve | ensure | stop | status | dashboard
Models come from config/machine.local.json. The dashboard is on http://127.0.0.1:8070/ (this machine only).
"""

from __future__ import annotations

import http.client
import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import webbrowser
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import serve
from scripts.serve import MACHINE, healthy, load_json, write_json

PORT = int(os.environ.get("LOCAL_LLM_GATEWAY_PORT", "8070"))
GATE_DIR = REPO_ROOT / "runs" / "gateway"
STATE = GATE_DIR / "state.json"
USAGE = GATE_DIR / "usage.jsonl"
PAGE = Path(__file__).with_name("dashboard.html")
OPENCODE_DB = Path.home() / ".local" / "share" / "opencode" / "opencode.db"


class SwitchError(RuntimeError):
    pass


def configured_models() -> list[dict[str, Any]]:
    """[{alias, label, ctx, launch | command + state_file}] for this machine."""
    machine = load_json(MACHINE)
    if machine.get("models"):
        return machine["models"]
    out = []
    if machine.get("launch"):
        out.append({"label": machine.get("label", machine["launch"]["alias"]), "launch": machine["launch"]})
    if machine.get("second"):
        out.append(machine["second"])
    return [{"alias": m["launch"]["alias"], "ctx": m["launch"]["ctx"], **m} for m in out]


# ---------------------------------------------------------------- backends

def backend_state(models: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The model server that is loaded now, whoever started it."""
    st = serve.running()
    if st:
        return st
    for path in {m["state_file"] for m in models if m.get("state_file")}:
        st = load_json(Path(path))
        if st.get("port") and healthy(int(st["port"])):
            return st
    return None


def start_backend(model: dict[str, Any], timeout_sec: int = 600) -> dict[str, Any]:
    if model.get("launch"):
        return serve.start(model["launch"], timeout_sec=timeout_sec)
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    # The start script would also rewrite OpenCode's config; mid-session that must not happen.
    env = {**os.environ, "OPENCODE_CFG": str(GATE_DIR / "no-config-sync")}
    with (GATE_DIR / "backend.log").open("w") as log:
        proc = subprocess.Popen([os.path.expanduser(a) for a in model["command"]], stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, env=env, start_new_session=True)
    end = time.time() + timeout_sec
    while time.time() < end:
        st = load_json(Path(model["state_file"]))
        if st.get("alias") == model["alias"] and healthy(int(st["port"])):
            return st
        if proc.poll() not in (None, 0):
            break
        time.sleep(0.5)
    raise SwitchError(f"{model['alias']} did not start; see {GATE_DIR / 'backend.log'}")


def benchmark_on(port: int) -> bool:
    """A benchmark is using this server, so unloading its model would ruin the result."""
    out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    return any("scripts/run_eval.py" in ln and f":{port} " in ln + " " for ln in out.splitlines())


class Switcher:
    """Loads one model at a time. A switch waits until running answers are finished."""

    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.active = 0
        self.loading: str | None = None

    def acquire(self, alias: str | None) -> dict[str, Any]:
        """Make `alias` the loaded model and reserve it; pair every call with release()."""
        models = configured_models()
        by_alias = {m["alias"]: m for m in models}
        with self.cond:
            self.cond.wait_for(lambda: self.loading is None)
            cur = backend_state(models)
            if not alias or alias not in by_alias:
                if alias and alias not in ("default", "local"):
                    raise SwitchError(f"unknown model '{alias}'. Available: {', '.join(by_alias)}")
                alias = cur["alias"] if cur else models[0]["alias"] if models else None
                if not alias:
                    raise SwitchError("no models configured; run python3 scripts/autosetup.py propose")
            if cur and cur["alias"] == alias:
                self.active += 1
                return cur
            self.loading = alias  # new requests queue behind this switch
            try:
                self.cond.wait_for(lambda: self.active == 0)
                if cur and benchmark_on(int(cur["port"])):
                    raise SwitchError("a benchmark is running on the loaded model; switch after it finishes")
            except BaseException:
                self.loading = None
                self.cond.notify_all()
                raise
        t0 = time.time()
        try:
            st = start_backend(by_alias[alias])
        except Exception as exc:
            log_usage({"event": "switch_failed", "model": alias, "error": str(exc)})
            with self.cond:
                self.loading = None
                self.cond.notify_all()
            raise SwitchError(str(exc)) from exc
        log_usage({"event": "switch", "from": cur["alias"] if cur else None, "model": alias, "sec": round(time.time() - t0, 1)})
        with self.cond:
            self.loading = None
            self.active += 1
            self.cond.notify_all()
        publish(st)
        return st

    def release(self) -> None:
        with self.cond:
            self.active -= 1
            self.cond.notify_all()


SWITCHER = Switcher()
_LOG_LOCK = threading.Lock()


def publish(backend: dict[str, Any] | None) -> None:
    """Our own state file; addy's session watcher reads model and context size from it."""
    backend = backend or {}
    write_json(STATE, {"pid": os.getpid(), "host": "127.0.0.1", "port": PORT, "alias": backend.get("alias"), "ctx": backend.get("ctx")})


def log_usage(rec: dict[str, Any]) -> None:
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    with _LOG_LOCK, USAGE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": round(time.time(), 1), **rec}) + "\n")


# ---------------------------------------------------------------- statistics

def opencode_usage(db: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(messages with token counts, sessions) from OpenCode's own history, opened read-only."""
    if not db.is_file():
        return [], []
    with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)) as con:
        con.row_factory = sqlite3.Row
        msgs = [dict(r) for r in con.execute(
            """SELECT session_id AS session, time_created / 1000.0 AS ts, json_extract(data, '$.model.id') AS model,
                      COALESCE(json_extract(data, '$.tokens.input'), 0) AS input,
                      COALESCE(json_extract(data, '$.tokens.cache.read'), 0) AS cached,
                      COALESCE(json_extract(data, '$.tokens.output'), 0) + COALESCE(json_extract(data, '$.tokens.reasoning'), 0) AS output,
                      json_extract(data, '$.error.type') IS NOT NULL AS failed
               FROM session_message WHERE type = 'assistant'""")]
        sessions = [dict(r) for r in con.execute(
            """SELECT id, parent_id AS parent, title, directory, time_created / 1000.0 AS started, time_updated / 1000.0 AS updated
               FROM session_v2 ORDER BY time_updated DESC""")]
    return msgs, sessions


def read_usage() -> list[dict[str, Any]]:
    out = []
    if USAGE.is_file():
        for line in USAGE.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def stats(db: Path = OPENCODE_DB) -> dict[str, Any]:
    """Everything the dashboard shows. OpenCode's history covers its own sessions; other clients come from our log."""
    problem = None
    try:
        msgs, sessions = opencode_usage(db)
    except sqlite3.Error as exc:  # OpenCode changed its format or the file is busy: still show our own log
        msgs, sessions, problem = [], [], f"OpenCode's history could not be read: {exc}"
    log = read_usage()
    requests = [r for r in log if r.get("event") == "request"]
    known = {s["id"] for s in sessions}
    calls = msgs + [r for r in requests if r.get("session") not in known]
    models = configured_models()
    cur = backend_state(models)
    per: dict[str, dict[str, Any]] = {}
    for m in msgs:
        s = per.setdefault(m["session"], {"messages": 0, "input": 0, "cached": 0, "output": 0, "models": []})
        s["messages"] += 1
        for k in ("input", "cached", "output"):
            s[k] += m[k]
        if m["model"] and m["model"] not in s["models"]:
            s["models"].append(m["model"])
    blank = {"messages": 0, "input": 0, "cached": 0, "output": 0, "models": []}
    return {
        "now": time.time(), "problem": problem,
        "models": [{"alias": m["alias"], "label": m["label"], "ctx": m["ctx"]} for m in models],
        "loaded": cur["alias"] if cur else None, "loading": SWITCHER.loading, "busy": SWITCHER.active > 0,
        "calls": [{k: c.get(k) for k in ("ts", "model", "input", "cached", "output", "failed")} for c in calls],
        "sessions": [{**s, **per.get(s["id"], blank)} for s in sessions],
        "requests": requests[-1000:],
        "switches": [r for r in log if str(r.get("event", "")).startswith("switch")][-50:],
    }


# ---------------------------------------------------------------- http

def usage_from(payload: dict[str, Any], rec: dict[str, Any]) -> None:
    """Pick token counts and speed out of a llama-server response or final stream chunk."""
    u, t = payload.get("usage") or {}, payload.get("timings") or {}
    if u:
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        rec.update(input=u.get("prompt_tokens", 0) - cached, cached=cached, output=u.get("completion_tokens", 0))
    if t.get("predicted_per_second"):
        rec["tps"] = round(t["predicted_per_second"], 1)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args: Any) -> None:
        pass

    def send(self, code: int, body: bytes | dict[str, Any], ctype: str = "application/json") -> None:
        data = json.dumps(body).encode() if isinstance(body, dict) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def fail(self, code: int, msg: str) -> None:
        self.send(code, {"error": {"message": msg, "type": "gateway_error", "code": code}})

    def trusted(self) -> bool:
        """Only this machine's own programs and our own page: other websites open in a browser are refused."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        origin = self.headers.get("Origin")
        return host in ("127.0.0.1", "localhost") and (not origin or origin in (f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"))

    def do_GET(self) -> None:
        if not self.trusted():
            return self.fail(403, "only available on this machine")
        path = self.path.split("?")[0]
        if path in ("/", "/dashboard"):
            return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/stats":
            return self.send(200, stats())
        if path == "/health":
            return self.send(200, {"status": "ok"})
        if path == "/v1/models":
            return self.send(200, {"object": "list", "data": [{"id": m["alias"], "object": "model", "owned_by": "local"} for m in configured_models()]})
        cur = backend_state(configured_models())
        if path in ("/slots", "/props") and cur:
            try:
                con = http.client.HTTPConnection("127.0.0.1", int(cur["port"]), timeout=5)
                con.request("GET", path)
                r = con.getresponse()
                return self.send(r.status, r.read())
            except OSError as exc:
                return self.fail(502, str(exc))
        self.fail(404, "not found")

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if not self.trusted():
            return self.fail(403, "only available on this machine")
        try:
            req = json.loads(body or b"{}")
        except ValueError:
            return self.fail(400, "body is not JSON")
        if self.path == "/api/switch":
            try:
                st = SWITCHER.acquire(req.get("model"))
                SWITCHER.release()
                return self.send(200, {"loaded": st["alias"]})
            except SwitchError as exc:
                return self.fail(409, str(exc))
        if not self.path.startswith("/v1/"):
            return self.fail(404, "not found")
        try:
            backend = SWITCHER.acquire(req.get("model"))
        except SwitchError as exc:
            return self.fail(503, str(exc))
        try:
            self.forward(req, backend)
        finally:
            SWITCHER.release()

    def forward(self, req: dict[str, Any], backend: dict[str, Any]) -> None:
        if req.get("stream"):
            req["stream_options"] = {**(req.get("stream_options") or {}), "include_usage": True}
        rec: dict[str, Any] = {"event": "request", "model": backend["alias"], "session": self.headers.get("x-opencode-session-id"),
                               "input": 0, "cached": 0, "output": 0, "tps": None, "failed": False}
        t0, started = time.time(), False
        con = http.client.HTTPConnection("127.0.0.1", int(backend["port"]), timeout=1800)
        try:
            con.request("POST", self.path, json.dumps(req).encode(), {"Content-Type": "application/json"})
            r = con.getresponse()
            rec["failed"] = r.status >= 400
            ctype = r.getheader("Content-Type") or "application/json"
            if "event-stream" not in ctype:
                data = r.read()
                try:
                    usage_from(json.loads(data), rec)
                except (ValueError, AttributeError):
                    pass
                started = True
                self.send(r.status, data, ctype)
                return
            started = True
            self.send_response(r.status)
            self.send_header("Content-Type", ctype)
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            for line in r:  # server-sent events, passed on line by line
                self.wfile.write(line)
                self.wfile.flush()
                if line.startswith(b"data: {") and (b'"usage"' in line or b'"timings"' in line):
                    usage_from(json.loads(line[6:]), rec)
        except (BrokenPipeError, ConnectionResetError):
            rec["cancelled"] = True  # the client stopped; closing the connection stops the model too
            self.close_connection = True
        except (OSError, http.client.HTTPException) as exc:
            rec["failed"] = True
            self.close_connection = True
            if not started:
                self.fail(502, f"model server error: {exc}")
        finally:
            con.close()
            log_usage({**rec, "sec": round(time.time() - t0, 1)})


# ---------------------------------------------------------------- commands

def ours() -> dict[str, Any] | None:
    st = load_json(STATE)
    if not st:
        return None
    cmd = subprocess.run(["ps", "-o", "args=", "-p", str(st["pid"])], capture_output=True, text=True).stdout
    return st if "gateway.py" in cmd and healthy(int(st["port"])) else None


def ensure() -> str:
    """Start the gateway in the background if needed; returns its address."""
    if not ours():
        GATE_DIR.mkdir(parents=True, exist_ok=True)
        with (GATE_DIR / "gateway.log").open("a") as log:
            proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "serve"], cwd=REPO_ROOT, stdout=log,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        for _ in range(50):
            time.sleep(0.2)
            if ours():
                break
            if proc.poll() is not None:
                raise RuntimeError(f"the gateway did not start (is port {PORT} in use?); see {GATE_DIR / 'gateway.log'}")
    return f"http://127.0.0.1:{PORT}"


def main(argv: list[str] | None = None) -> int:
    cmd = (sys.argv[1:] if argv is None else argv)[:1]
    if cmd == ["serve"]:
        httpd = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
        httpd.daemon_threads = True
        publish(backend_state(configured_models()))
        httpd.serve_forever()
    elif cmd == ["ensure"]:
        print(ensure())
    elif cmd == ["stop"]:
        st = ours()
        if st:
            os.kill(int(st["pid"]), signal.SIGTERM)
            STATE.unlink(missing_ok=True)
        print("stopped" if st else "not running")
    elif cmd == ["status"]:
        st = ours()
        print(f"gateway on http://127.0.0.1:{st['port']}, model {st['alias'] or 'not loaded'}" if st else "gateway not running")
    elif cmd == ["dashboard"]:
        url = ensure() + "/"
        print(url)
        webbrowser.open(url)
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
