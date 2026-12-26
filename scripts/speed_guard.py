#!/usr/bin/env python3
"""Pause benchmark runs while the model server is abnormally slow, and resume once it recovers.

Watches the running llama-server's log (found through /proc/<pid>/fd/1). When the median
generation speed over the last WINDOW seconds falls below MIN_TPS, it:
  1. pauses every scripts/run_eval.py process (SIGSTOP) and logs why;
  2. waits for the in-flight generation to end, then probes the server with a short request;
  3. after two slow probes, restarts the server that scripts/serve.py manages (any other server is left alone),
     and probes again;
  4. resumes the runs (SIGCONT) once a probe is fast again, or after 45 minutes so the queue never hangs.
Every pause is written to eval/results/slow_windows.log with the result file that was running,
so that result's timing is known to include the pause.

Usage: speed_guard.py --watch PID [--min-tps N --recovered-tps N]   (exits when PID exits)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import serve
LOG = ROOT / "eval/results/slow_windows.log"
QUEUE_LOG = ROOT / "eval/results/queue.log"
MIN_TPS = 10.0
WINDOW = 300  # seconds of slow samples before pausing
MIN_SAMPLES = 20
RECOVERED_TPS = 14.0
MAX_PAUSE = 2700  # never hold the queue longer than this
TG_RE = re.compile(r"^(\d+)\.(\d+)\.\d+\.\d+ .*tg_3s =\s*([\d.]+) t/s")


def note(msg: str) -> None:
    line = f"{time.strftime('%F %T')} guard: {msg}"
    for path in (LOG, QUEUE_LOG):
        with path.open("a") as f:
            f.write(line + "\n")
    try:
        subprocess.run(["notify-send", "Benchmark speed guard", msg], timeout=5,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def servers() -> list[tuple[int, Path, int]]:
    out = []
    for pid in subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True).stdout.split():
        try:
            log = Path(os.readlink(f"/proc/{pid}/fd/1"))
            args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            port = int(args[args.index(b"--port") + 1])
            out.append((int(pid), log, port))
        except (OSError, ValueError, IndexError):
            continue
    return out


def recent_speeds(lines: list[str], now_s: float) -> list[float]:
    """tg_3s samples whose log timestamp (minutes.seconds since server start) is within WINDOW of the newest."""
    samples = []
    for line in lines:
        m = TG_RE.match(line)
        if m:
            samples.append((int(m.group(1)) * 60 + int(m.group(2)), float(m.group(3))))
    if not samples:
        return []
    newest = samples[-1][0]
    if now_s - newest > 60:  # nothing generated in the last minute: no evidence either way
        return []
    return [tps for t, tps in samples if newest - t <= WINDOW]


def is_slow(speeds: list[float]) -> bool:
    return len(speeds) >= MIN_SAMPLES and statistics.median(speeds) < MIN_TPS


def tail(path: Path, nbytes: int = 400_000) -> list[str]:
    with path.open("rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - nbytes))
        return f.read().decode(errors="replace").splitlines()


def server_uptime_s(pid: int) -> float:
    ticks = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
    return float(Path("/proc/uptime").read_text().split()[0]) - ticks / os.sysconf("SC_CLK_TCK")


def eval_pids() -> list[tuple[int, str]]:
    out = []
    for pid in subprocess.run(["pgrep", "-f", "scripts/run_eval.py"], capture_output=True, text=True).stdout.split():
        try:
            args = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
            if "python" not in Path(args[0]).name:
                continue
            outname = args[args.index("--output") + 1] if "--output" in args else "?"
            out.append((int(pid), outname))
        except (OSError, ValueError):
            continue
    return out


def probe(port: int) -> float | None:
    body = json.dumps({"messages": [{"role": "user", "content": "Count from 1 to 60, one number per line."}],
                       "max_tokens": 96, "temperature": 0,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=240) as r:
            return float(json.load(r).get("timings", {}).get("predicted_per_second") or 0) or None
    except Exception:
        return None


def gpu_state() -> str:
    q = "pstate,clocks.mem,power.draw,clocks_event_reasons.sw_power_cap"
    return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()


def wait_idle(log: Path, quiet_s: int = 20, limit_s: int = 600) -> None:
    """Wait until the server log stops growing (the in-flight request finished or the client gave up)."""
    end = time.time() + limit_s
    size, still = log.stat().st_size, 0
    while time.time() < end and still < quiet_s:
        time.sleep(5)
        new = log.stat().st_size
        still = still + 5 if new == size else 0
        size = new


def restart_managed(port: int) -> bool:
    """Restart the server only if scripts/serve.py started it; keep its port so the runs can carry on."""
    st = serve.load_json(serve.STATE)
    if st.get("port") != port:
        return False
    note("restarting the managed server")
    try:
        serve.stop()
        return serve.start(st["launch"])["port"] == port
    except Exception as exc:
        note(f"restart failed: {exc}")
        return False


def handle_slow(pid: int, log: Path, port: int, median: float) -> None:
    paused = eval_pids()
    for p, _ in paused:
        os.kill(p, signal.SIGSTOP)
    names = ", ".join(sorted({Path(o).stem for _, o in paused})) or "none"
    note(f"PAUSED runs ({names}): median {median:.1f} tok/s for {WINDOW // 60} min; GPU {gpu_state()}")
    wait_idle(log)
    slow_probes, restarted, give_up = 0, False, time.time() + MAX_PAUSE
    while True:
        tps = probe(port)
        note(f"probe: {tps if tps is None else round(tps, 1)} tok/s; GPU {gpu_state()}")
        if tps and tps >= RECOVERED_TPS:
            break
        if time.time() > give_up:
            note(f"speed did not recover in {MAX_PAUSE // 60} min; resuming anyway so the queue cannot hang")
            break
        slow_probes += 1
        if slow_probes >= 2 and not restarted:
            restarted = restart_managed(port)
            if not restarted:
                note("server could not be restarted by the guard; waiting for the GPU watchdog")
        time.sleep(120)
    for p, _ in paused:
        try:
            os.kill(p, signal.SIGCONT)
        except ProcessLookupError:
            pass
    note(f"RESUMED runs ({names}); their timings include this pause")


def main() -> None:
    global MIN_TPS, RECOVERED_TPS
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", type=int, required=True, help="exit when this PID exits")
    ap.add_argument("--min-tps", type=float, default=MIN_TPS, help="pause below this median speed")
    ap.add_argument("--recovered-tps", type=float, default=RECOVERED_TPS, help="resume once a probe reaches this speed")
    args = ap.parse_args()
    MIN_TPS, RECOVERED_TPS = args.min_tps, args.recovered_tps
    note(f"started (pause below {MIN_TPS} tok/s for {WINDOW // 60} min)")
    while True:
        try:
            os.kill(args.watch, 0)
        except ProcessLookupError:
            note("watched queue finished; guard exiting")
            return
        for pid, log, port in servers():
            try:
                speeds = recent_speeds(tail(log), server_uptime_s(pid))
            except OSError:
                continue
            if is_slow(speeds):
                handle_slow(pid, log, port, statistics.median(speeds))
        time.sleep(30)


if __name__ == "__main__":
    main()
