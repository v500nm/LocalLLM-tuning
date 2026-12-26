"""Start, stop and probe the local model server that autosetup configured for this machine.

Usage: python3 scripts/serve.py start | stop | status | dashboard | code [opencode args...]
In OpenCode, /models switches between the models of this machine in the same session (scripts/gateway.py).
Settings come from config/machine.local.json (written by scripts/autosetup.py), never from this file.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MACHINE = REPO_ROOT / "config" / "machine.local.json"
RUN_DIR = REPO_ROOT / "runs" / "setup"
STATE = RUN_DIR / "server.json"
SERVER_LOG = RUN_DIR / "server.log"


def load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def running() -> dict[str, Any] | None:
    """Our server's state, only if that same process is alive and answering."""
    st = load_json(STATE)
    return st if st and _is_ours(int(st["pid"])) and healthy(int(st["port"])) else None


def _is_ours(pid: int) -> bool:
    out = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout
    return "llama-server" in out


def free_port(start: int = 8080) -> int:
    for port in range(start, start + 100):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("no free port between 8080 and 8179")


def server_argv(launch: dict[str, Any], port: int) -> list[str]:
    """llama-server command line for one launch configuration."""
    argv = [launch["server_bin"], "-m", launch["model_path"], "--alias", launch["alias"],
            "-np", "1", "-c", str(launch["ctx"]), "-t", str(launch["threads"]), "--jinja",
            "--host", "127.0.0.1", "--port", str(port)]
    if launch["mode"] == "cpu":
        argv += ["-ngl", "0"]
    else:
        argv += ["-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]
    if launch["mode"] == "hybrid":
        argv += ["--n-cpu-moe", str(launch["n_cpu_moe"]), "-b", "2048", "-ub", "768"]
    argv += launch.get("server_args", [])
    if launch.get("thinking") == "off":
        argv += ["--chat-template-kwargs", '{"enable_thinking":false}']
    return argv


def start(launch: dict[str, Any], *, timeout_sec: int = 300) -> dict[str, Any]:
    """Start the server (or reuse it when already running with the same settings)."""
    cur = running()
    if cur and cur.get("launch") == launch:
        return cur
    stop()
    port = free_port()
    env = dict(os.environ)
    lib = str(Path(launch["server_bin"]).resolve().parent)
    env["LD_LIBRARY_PATH"] = lib + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    with SERVER_LOG.open("w") as log:
        proc = subprocess.Popen(server_argv(launch, port), stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, env=env, start_new_session=True)
    end = time.time() + timeout_sec
    while time.time() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {proc.returncode}; see {SERVER_LOG}")
        if healthy(port):
            st = {"pid": proc.pid, "port": port, "alias": launch["alias"], "ctx": launch["ctx"], "launch": launch}
            write_json(STATE, st)
            return st
        time.sleep(1)
    proc.terminate()
    raise RuntimeError(f"llama-server was not healthy after {timeout_sec}s; see {SERVER_LOG}")


def stop() -> bool:
    """Stop only the server recorded in our own state file."""
    st = load_json(STATE)
    STATE.unlink(missing_ok=True)
    if not st or not _is_ours(int(st["pid"])):
        return False
    pid = int(st["pid"])
    os.kill(pid, signal.SIGTERM)
    for _ in range(60):
        try:
            os.waitpid(pid, os.WNOHANG)  # reap it when it is our own child
        except ChildProcessError:
            pass
        if not _is_ours(pid):
            return True
        time.sleep(0.5)
    os.kill(pid, signal.SIGKILL)
    return True


def probe(port: int, tokens: int = 96) -> float:
    """Generation speed in tokens per second, reported by the server itself."""
    body = json.dumps({"messages": [{"role": "user", "content": "Count from 1 to 60, one number per line."}],
                       "max_tokens": tokens, "temperature": 0,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return float(json.load(r)["timings"]["predicted_per_second"])


def sync_opencode(cfg_path: Path, base_url: str, models: list[dict[str, Any]]) -> None:
    """Add our provider and all its models to OpenCode's config; keep everything else, and back up the original once."""
    data: dict[str, Any] = {"$schema": "https://opencode.ai/config.json"}
    if cfg_path.is_file():
        data = json.loads(cfg_path.read_text(encoding="utf-8"))  # invalid JSON stops here, file untouched
        backup = cfg_path.with_name(cfg_path.name + ".before-local-llm")
        if not backup.exists():
            shutil.copyfile(cfg_path, backup)
    prov = data.setdefault("provider", {}).setdefault("local-llm", {
        "npm": "@ai-sdk/openai-compatible", "name": "Local models", "models": {}})
    prov["options"] = {"baseURL": f"{base_url}/v1", "apiKey": "local-no-key"}
    prov["models"] = {m["alias"]: {"name": m["label"], "limit": {"context": m["ctx"], "output": 8192}} for m in models}
    names = [f"local-llm/{m['alias']}" for m in models]
    if not data.get("model") or (str(data["model"]).startswith("local-llm/") and data["model"] not in names):
        data["model"] = names[0]
    write_json(cfg_path, data)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args.pop(0) if args else "status"
    if cmd == "status":
        st = running()
        print(f"{st['alias']} on http://127.0.0.1:{st['port']} (ctx {st['ctx']}, pid {st['pid']})" if st else "not running")
        return 0
    from scripts import gateway
    if cmd == "stop":
        gateway.main(["stop"])
        print("model server stopped" if stop() else "model server not running")
        return 0
    if cmd not in ("start", "code", "dashboard"):
        print(__doc__)
        return 2
    models = gateway.configured_models()
    if not models:
        print("Not set up on this machine yet. Run: python3 scripts/autosetup.py propose")
        return 2
    if cmd == "dashboard":
        return gateway.main(["dashboard"])
    url = gateway.ensure()
    cfg = Path.home() / ".config" / "opencode" / "opencode.json"
    if cfg.is_file():
        sync_opencode(cfg, url, models)
    print(f"ready: {url} (models: {', '.join(m['alias'] for m in models)}; each loads on first use)")
    if cmd == "code":
        exe = shutil.which("opencode") or str(Path.home() / ".local" / "bin" / "opencode")
        os.execv(exe, [exe, *args])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
