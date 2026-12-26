"""Detect this machine, propose models and a plan, then set everything up unattended after one approval.

  propose [--model PROFILE] [--train auto|always|never] [--no-ollama]
          [--second PROFILE | --no-second] [--runs N]
                      detect the hardware, save the plan, print it with its plan id (changes nothing else)
  run --approve ID    carry out exactly that plan in the background (add --foreground to stay attached)
  run                 resume an approved plan after a stop, reboot or failure
  status              stage, progress and ETA
  adopt               mark this machine as already set up by hand
  hook                one short note for an agent's session start

Never done here: sudo, paid services, uploads, or anything not listed in the approved plan.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import gateway, serve
from scripts.doctor import detect_hardware, fit_for, load_catalogue, recommend_setup
from scripts.serve import MACHINE, RUN_DIR, load_json, write_json

STATE = RUN_DIR / "state.json"
RUN_LOG = RUN_DIR / "run.log"
SOURCES = REPO_ROOT / "config" / "sources.local.json"
RESULTS = REPO_ROOT / "eval" / "results"
ALGO_TASKS = REPO_ROOT / "eval" / "tasks_algo_ml.jsonl"
REPO_TASKS = REPO_ROOT / "eval" / "tasks.jsonl"
INSTALL_DIR = Path(os.environ.get("LOCAL_LLM_HOME", str(Path.home() / ".local" / "share" / "local-llm")))
MODELS_DIR = Path(os.environ.get("LOCAL_LLM_MODELS", str(Path.home() / "models")))
BIN_DIR = Path.home() / ".local" / "bin"
OPENCODE_CFG = Path.home() / ".config" / "opencode" / "opencode.json"
DISK_MARGIN_GB = 10


class Blocked(RuntimeError):
    """The run cannot continue without the user; the message says exactly what is needed."""


def log(msg: str) -> None:
    print(f"{time.strftime('%F %T')} {msg}", flush=True)


# ---------------------------------------------------------------- plan

def fingerprint(hw: dict[str, Any]) -> str:
    """Identifies a machine, so settings copied from another laptop are not trusted."""
    key = [hw["os"], hw["arch"], hw["cpu_name"], round(hw["ram_gb"]), hw["gpu_name"], platform.node()]
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()[:12]


def platform_key(hw: dict[str, Any]) -> str:
    arch = {"x86_64": "x64", "AMD64": "x64", "aarch64": "arm64"}.get(hw["arch"], hw["arch"])
    return f"{hw['os'].lower()}-{arch}"


def engine_build(hw: dict[str, Any], cat: dict[str, Any]) -> str | None:
    """Best prebuilt llama.cpp for this machine; an old NVIDIA driver falls back to Vulkan."""
    base, builds = platform_key(hw), cat["engine"]["builds"]
    order = {"cuda": ["cuda", "vulkan", "cpu"], "vulkan": ["vulkan", "cpu"], "metal": ["metal"]}.get(hw["gpu_backend"], ["cpu"])
    for backend in order:
        build = builds.get(f"{base}-{backend}")
        if build and (backend != "cuda" or hw["gpu_driver"] >= build["min_driver"]):
            return f"{base}-{backend}"
    return None


def model_by_profile(cat: dict[str, Any], profile: str) -> dict[str, Any]:
    for model in cat["models"]:
        if model["profile"] == profile:
            return model
    raise Blocked(f"'{profile}' is not in config/models.json (known: {', '.join(m['profile'] for m in cat['models'])})")


def ready_sources() -> dict[str, list[str]]:
    """Configured repos that exist here. Only paths are checked; nothing inside them is read."""
    data = load_json(SOURCES)
    return {k: [e["path"] for e in data.get(k, []) if Path(e["path"]).is_dir()] for k in ("allowed", "held_out")}


def training_outlook(option: dict[str, Any], mode: str, sources: dict[str, list[str]]) -> tuple[bool, str]:
    """Whether local training can happen, and why."""
    if mode == "never":
        return False, "off, as requested"
    if not option["can_finetune_locally"]:
        return False, (f"not possible on this machine: a LoRA of this model needs about {option['train_min_vram_gb']:.0f} GB of NVIDIA VRAM. "
                       "A rented GPU costs money, so it is never started without a separate yes")
    if not sources["allowed"]:
        return False, "needs at least one of your own repos with tests under `allowed` in config/sources.local.json"
    when = "always" if mode == "always" else "only if the tests score below the target"
    return True, f"{when}; data comes only from this model's own test-verified solutions"


def missing_packages(hw: dict[str, Any], want_ollama: bool) -> list[str]:
    """System packages only the user can install."""
    need = ["git"]
    if hw["os"] == "Linux":
        need += ["bwrap"] + (["zstd"] if want_ollama and not shutil.which("ollama") else [])
    names = {"bwrap": "bubblewrap"}
    return [names.get(t, t) for t in need if not shutil.which(t)]


def install_command(packages: list[str]) -> str:
    for tool, cmd in (("apt-get", "sudo apt-get install -y"), ("dnf", "sudo dnf install -y"),
                      ("pacman", "sudo pacman -S --needed"), ("zypper", "sudo zypper install -y"), ("brew", "brew install")):
        if shutil.which(tool):
            return f"{cmd} {' '.join(packages)}"
    return "install with your package manager: " + " ".join(packages)


def build_plan(hw: dict[str, Any], cat: dict[str, Any], *, model: str | None = None, train: str = "auto",
               ollama: bool = True, runs: int = 3, second: str | None = "auto") -> dict[str, Any]:
    if hw["os"] == "Windows":
        raise Blocked("Native Windows is not supported: the tests need a Linux sandbox. In an administrator PowerShell run "
                      "`wsl --install`, reboot, open Ubuntu, copy this project into its home folder and start again there. "
                      "WSL gets half the RAM by default; raise `memory=` in %UserProfile%\\.wslconfig first.")
    rec = recommend_setup(hw, cat)
    options = rec["options"]
    if not options:
        raise Blocked(f"No model in config/models.json fits {hw['ram_gb']} GB RAM and {hw['vram_mb'] / 1024:.1f} GB VRAM.")
    if model:
        model_by_profile(cat, model)
        option = next((o for o in options if o["profile"] == model), None)
        if not option:
            raise Blocked(f"{model} does not fit this machine. Models that fit: {', '.join(o['profile'] for o in options)}")
    else:
        option = options[0]
    entry = model_by_profile(cat, option["profile"])
    engine = engine_build(hw, cat)
    if not engine:
        raise Blocked(f"No prebuilt llama.cpp for {platform_key(hw)} in config/models.json.")
    ollama_build = cat["ollama"]["builds"].get(platform_key(hw))
    want_ollama = ollama and not shutil.which("ollama") and bool(ollama_build)
    downloads = [{"what": "llama.cpp", **f} for f in cat["engine"]["builds"][engine]["files"]]
    downloads.append({"what": option["label"], **entry["file"]})
    smaller = options[options.index(option) + 1:]
    if second == "auto":
        extra = smaller[0] if smaller else None
    else:
        extra = next((o for o in options if o["profile"] == second and o is not option), None)
        if second and not extra:
            raise Blocked(f"{second} cannot be the second model here. Models that fit: {', '.join(o['profile'] for o in options if o is not option)}")
    if extra:
        downloads.append({"what": extra["label"] + ", second model", **model_by_profile(cat, extra["profile"])["file"]})
    if want_ollama:
        downloads.append({"what": "Ollama", **ollama_build})
    plan = {"fingerprint": fingerprint(hw), "profile": option["profile"], "label": option["label"], "mode": option["mode"],
            "ctx": option["ctx"], "second": {k: extra[k] for k in ("profile", "label", "mode", "ctx")} if extra else None, "engine": engine, "engine_version": cat["engine"]["version"], "train": train,
            "ollama": want_ollama, "opencode": not shutil.which("opencode"), "runs": runs, "downloads": downloads}
    plan["id"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:8]
    return plan


def render_plan(plan: dict[str, Any], hw: dict[str, Any], cat: dict[str, Any]) -> str:
    entry, sources = model_by_profile(cat, plan["profile"]), ready_sources()
    options = recommend_setup(hw, cat)["options"]
    option = next(o for o in options if o["profile"] == plan["profile"])
    total = sum(d["size"] for d in plan["downloads"]) / 1e9
    m = entry["measured"]
    out = [f"# Setup plan {plan['id']}", "",
           f"**This machine:** {hw['cpu_name']} ({hw['cpu_cores']} cores), {hw['ram_gb']} GB RAM, {hw['gpu_name'] if hw['vram_mb'] else 'no supported GPU'}"
           + (f" with {hw['vram_mb'] / 1024:.1f} GB VRAM" if hw["vram_mb"] else "")
           + f", {hw['free_disk_gb']} GB free disk, {hw['os']}{' (WSL)' if hw['wsl'] else ''}{', laptop' if hw['laptop'] else ''}", "",
           f"**Model:** {plan['label']}, {plan['mode']} mode, {plan['ctx']} tokens of context, {entry['licence']} licence"]
    if m:
        out.append(f"- Measured on {m['hardware']}: {m['tokens_per_sec']} tokens/s; strict pass "
                   + ", ".join(f"{v}% ({k})" for k, v in m["strict_pct"].items()) + ". Your numbers will differ.")
    else:
        out.append("- Not benchmarked by this project yet, so its accuracy and speed here are unknown until the tests run.")
    others = [o for o in options if o["profile"] != plan["profile"]]
    if others:
        out.append("- Others that fit: " + ", ".join(f"{o['label']} (`--model {o['profile']}`, {o['download_gb']} GB)" for o in others))
    trainable, why = training_outlook(option, plan["train"], sources)
    n_repo = len(sources["allowed"]) + len(sources["held_out"])
    out += ["", "**What runs after your approval, without further questions:**",
            f"1. Download {total:.1f} GB, each file checked by SHA-256 (files already here are reused):"]
    out += [f"   - {d['what']}: {d['size'] / 1e9:.2f} GB" for d in plan["downloads"]]
    out += [f"2. Install llama.cpp in `{INSTALL_DIR}` and the model in `{MODELS_DIR}`" + ("; install Ollama in `~/.local`" if plan["ollama"] else ""),
            "3. Start the server, find settings that fit your GPU, and measure the speed",
            "   - A local gateway lets you switch models inside one OpenCode session (`/models`) and shows a usage dashboard"
            + (f". Second model: {plan['second']['label']}, only speed-tested" if plan["second"] else ""),
            ("4. Install OpenCode with npm in `~/.local` and add" if plan["opencode"] else "4. Add")
            + " the models to OpenCode's config (your other settings are kept, and the original is backed up)",
            f"5. Test: unit tests, a smoke test, then 16 algorithm/ML tasks × {plan['runs']} run{'s' if plan['runs'] > 1 else ''}"
            + (f", plus tasks from your {n_repo} listed repos" if n_repo else ""),
            f"6. Training: {'yes, ' if trainable else 'no, '}{why}", "",
            "**Safeguards:** no sleep or lid suspend during the run, resumable downloads and stages, commands written by the model run in a "
            "no-network sandbox" + (", and runs pause if speed collapses." if hw["os"] == "Linux" else "."),
            "**Never:** sudo, paid services, uploads, or reading a repo you have not listed."]
    todo = []
    pkgs = missing_packages(hw, plan["ollama"])
    if pkgs:
        todo.append(f"Required first: `{install_command(pkgs)}`")
    if hw["os"] == "Linux" and hw["laptop"] and hw["gpu_backend"] == "cuda" and not hw["wsl"] and not Path("/usr/local/bin/gpu-nocap-watchdog").exists():
        todo.append("Recommended for overnight runs: `sudo bash scripts/gpu_power/install.sh` (turns off NVIDIA Dynamic Boost and adds a "
                    "watchdog that frees a GPU stuck at low power; undo with `uninstall.sh`)")
    if not n_repo:
        todo.append("Optional: copy config/sources.example.json to config/sources.local.json and list your own repos with tests, "
                    "to test on real work as well")
    if hw["laptop"]:
        todo.append("Keep the laptop plugged in")
    if todo:
        out += ["", "**For you to do:**"] + [f"- {t}" for t in todo]
    if m:
        out += ["", f"**Test time:** about {16 * plan['runs'] * m['mean_run_sec']['on'] / 60:.0f} minutes for the algorithm/ML tasks on the "
                "reference laptop. `status` shows a live ETA for this machine once each stage is under way."]
    return "\n".join(out)


# ---------------------------------------------------------------- downloads

def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def download(item: dict[str, Any], dest: Path, progress: Callable[[int, int, float], None] | None = None, *, tries: int = 12) -> Path:
    """Resumable download, verified by size and SHA-256. An existing correct file is reused, a different one is never overwritten."""
    if dest.exists():
        if dest.stat().st_size == item["size"] and sha256_of(dest) == item["sha256"]:
            log(f"already here and verified: {dest.name}")
            return dest
        raise Blocked(f"{dest} exists but is not the expected file. Move or rename it, then run again.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part, failures = dest.with_name(dest.name + ".part"), 0
    while (have := part.stat().st_size if part.exists() else 0) < item["size"]:
        t0, start = time.time(), have
        try:
            headers = {"User-Agent": "local-llm-setup"} | ({"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(urllib.request.Request(item["url"], headers=headers), timeout=60) as r:
                if have and r.status != 206:
                    have = start = 0  # the server ignored the range: start over
                with part.open("ab" if have else "wb") as f:
                    last = 0.0
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        have += len(chunk)
                        if progress and time.time() - last > 2:
                            last = time.time()
                            progress(have, item["size"], (have - start) / max(0.1, last - t0))
        except (urllib.error.URLError, OSError) as exc:
            failures = 1 if have > start else failures + 1
            if failures >= tries:
                raise Blocked(f"download of {dest.name} keeps failing: {exc}") from exc
            wait = min(120, 5 * 2**failures)
            log(f"download interrupted ({exc}); retrying in {wait}s from {have / 1e9:.2f} GB")
            time.sleep(wait)
    if part.stat().st_size != item["size"] or sha256_of(part) != item["sha256"]:
        part.unlink()
        raise Blocked(f"{dest.name} failed its checksum and was deleted. Run again to retry; if it repeats, do not use the file.")
    part.rename(dest)
    log(f"downloaded and verified: {dest.name}")
    return dest


def extract_flat(archives: list[Path], dest: Path) -> None:
    """Unpack archives and put every file of their top-level folders directly in dest."""
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "flat").mkdir(parents=True)
    for i, arc in enumerate(archives):
        with tarfile.open(arc) as tar:
            tar.extractall(tmp / str(i), filter="data")
        for top in (tmp / str(i)).iterdir():
            for item in (list(top.iterdir()) if top.is_dir() else [top]):
                shutil.move(str(item), str(tmp / "flat" / item.name))
    (tmp / "flat").rename(dest)
    shutil.rmtree(tmp)


# ---------------------------------------------------------------- stages

class Run:
    def __init__(self, plan: dict[str, Any], hw: dict[str, Any], cat: dict[str, Any]):
        self.plan, self.hw, self.cat = plan, hw, cat
        self.entry = model_by_profile(cat, plan["profile"])
        self.state = load_json(STATE)
        if self.state.get("plan_id") != plan["id"]:
            self.state = {"plan_id": plan["id"], "stages": {}, "notes": []}
        self.engine_dir = INSTALL_DIR / "engine" / f"{plan['engine_version']}-{plan['engine']}"

    def save(self, **kw: Any) -> None:
        self.state.update(kw)
        write_json(STATE, self.state)

    def note(self, msg: str) -> None:
        log(msg)
        if msg not in self.state["notes"]:
            self.state["notes"].append(msg)
        self.save()

    def cmd(self, args: list[str], *, log_name: str, env: dict[str, str] | None = None) -> int:
        """Run a project command, output to runs/setup/<log_name>.log."""
        with (RUN_DIR / f"{log_name}.log").open("w") as out:
            return subprocess.run(args, cwd=REPO_ROOT, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                  env={**os.environ, **(env or {})}).returncode

    def fetch(self, item: dict[str, Any], dest: Path) -> Path:
        def progress(have: int, size: int, rate: float) -> None:
            self.save(progress={"done": have, "total": size, "per_sec": rate, "unit": "bytes"})
        path = download(item, dest, progress)
        self.save(progress=None)
        return path

    # -- 1
    def preflight(self) -> None:
        if sys.version_info < (3, 10):
            raise Blocked("Python 3.10 or newer is required.")
        pkgs = missing_packages(self.hw, self.plan["ollama"])
        if pkgs:
            raise Blocked(f"Install these first: {install_command(pkgs)}")
        from scripts.harness import run_in_workspace, sandbox_available
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            code, out = run_in_workspace(Path(tmp), "echo ok > probe && cat probe") if sandbox_available() else (1, "sandbox tool missing")
        if code != 0 or "ok" not in out:
            raise Blocked("The test sandbox does not work here, and commands written by a model are never run without it. "
                          "On Ubuntu 24.04+ this usually means AppArmor blocks bubblewrap's user namespaces. Output: " + out.strip()[-300:])
        have = sum(p.stat().st_size for p in (MODELS_DIR / self.entry["file"]["name"],
                                              MODELS_DIR / (self.entry["file"]["name"] + ".part")) if p.exists())
        need = (sum(d["size"] for d in self.plan["downloads"]) - have) / 1024**3 + DISK_MARGIN_GB
        if self.hw["free_disk_gb"] < need:
            raise Blocked(f"Needs {need:.0f} GB of free disk; {self.hw['free_disk_gb']} GB is free.")

    # -- 2
    def engine(self) -> None:
        server = self.engine_dir / "llama-server"
        if not server.exists():
            cache = INSTALL_DIR / "downloads"
            archives = [self.fetch(f, cache / f["url"].rsplit("/", 1)[1]) for f in self.cat["engine"]["builds"][self.plan["engine"]]["files"]]
            extract_flat(archives, self.engine_dir)
            for arc in archives:
                arc.unlink()
        env = {**os.environ, "LD_LIBRARY_PATH": str(self.engine_dir)}
        res = subprocess.run([str(server), "--list-devices"], capture_output=True, text=True, env=env, timeout=60)
        text = res.stdout + res.stderr
        if res.returncode != 0:
            raise Blocked(f"The prebuilt llama-server does not run here: {text.strip()[-400:]}")
        backend = self.plan["engine"].rsplit("-", 1)[1]
        marker = {"cuda": "CUDA0", "vulkan": "Vulkan0", "metal": "M"}.get(backend)
        if marker and marker not in text:
            raise Blocked(f"llama-server runs but does not see the GPU through {backend}. Devices: {text.strip()[-300:]}")

    # -- 3
    def ollama(self) -> None:
        if not self.plan["ollama"] or shutil.which("ollama") or (BIN_DIR / "ollama").exists():
            return
        build = self.cat["ollama"]["builds"][platform_key(self.hw)]
        arc = self.fetch(build, INSTALL_DIR / "downloads" / build["url"].rsplit("/", 1)[1])
        dest = INSTALL_DIR / "ollama"
        dest.mkdir(parents=True, exist_ok=True)
        flag = ["--zstd"] if arc.name.endswith(".zst") else []
        if self.cmd(["tar", *flag, "-xf", str(arc), "-C", str(dest)], log_name="ollama") != 0:
            raise Blocked(f"Ollama could not be unpacked; see {RUN_DIR / 'ollama.log'}")
        exe = next((p for p in (dest / "bin" / "ollama", dest / "ollama") if p.exists()), None)
        if not exe:
            raise Blocked(f"No ollama binary in {dest}")
        BIN_DIR.mkdir(parents=True, exist_ok=True)
        (BIN_DIR / "ollama").symlink_to(exe)
        arc.unlink()

    # -- 4
    def model(self) -> None:
        self.fetch(self.entry["file"], MODELS_DIR / self.entry["file"]["name"])
        if self.plan["second"]:
            extra = model_by_profile(self.cat, self.plan["second"]["profile"])["file"]
            self.fetch(extra, MODELS_DIR / extra["name"])

    # -- 5
    def launch_ladder(self, choice: dict[str, Any]) -> list[dict[str, Any]]:
        """Launch settings for one model, from best to safest. choice: {profile, mode, ctx}."""
        entry = model_by_profile(self.cat, choice["profile"])
        base = {"server_bin": str(self.engine_dir / "llama-server"), "model_path": str(MODELS_DIR / entry["file"]["name"]),
                "alias": entry["alias"], "threads": self.hw["cpu_cores"], "mode": choice["mode"],
                "ctx": choice["ctx"], "server_args": entry["server_args"], "thinking": "on"}
        ctxs = [c for c in (choice["ctx"], choice["ctx"] // 2, 16384) if c >= 16384]
        if choice["mode"] != "hybrid":
            return [{**base, "ctx": c} for c in dict.fromkeys(ctxs)]
        layers = entry["moe_layers"]
        per_layer = entry["file"]["size"] / 1024**3 / layers
        spare = max(0.0, self.hw["vram_mb"] / 1024 - 4.0) * 0.85
        first = max(0, layers - int(spare / per_layer))
        ladder = [{**base, "n_cpu_moe": n} for n in dict.fromkeys([first, min(layers, first + 4), layers])]
        return ladder + [{**base, "n_cpu_moe": layers, "ctx": c} for c in ctxs[1:]]

    def find_launch(self, choice: dict[str, Any]) -> tuple[dict[str, Any], float]:
        """The first settings that start and answer, with their speed."""
        errors = []
        for launch in self.launch_ladder(choice):
            what = f"ctx={launch['ctx']}" + (f", {launch['n_cpu_moe']} expert layers in RAM" if "n_cpu_moe" in launch else "")
            try:
                st = serve.start(launch, timeout_sec=600)
                serve.probe(st["port"], 32)  # warm-up
                tps = serve.probe(st["port"])
            except Exception as exc:
                serve.stop()
                errors.append(f"{what}: {exc}")
                log(f"did not work: {errors[-1]}")
                continue
            self.note(f"{launch['alias']} runs with {what} at {tps:.1f} tokens/s" + (", which is slow for daily use" if tps < 5 else ""))
            return launch, tps
        raise Blocked("The model server would not run with any setting:\n  " + "\n  ".join(errors))

    def tune(self) -> None:
        second = None
        if self.plan["second"]:
            try:
                second = {"label": self.plan["second"]["label"], "launch": self.find_launch(self.plan["second"])[0]}
            except Blocked as exc:  # it is only an extra; the main model still gets set up
                self.note(f"The second model is left out. {exc}")
        launch, tps = self.find_launch(self.plan)
        machine = load_json(MACHINE)
        machine.update(launch=launch, second=second, tokens_per_sec=round(tps, 1))
        write_json(MACHINE, machine)
        write_json(REPO_ROOT / "config" / "active.json", {"profile": self.plan["profile"]})
        template = REPO_ROOT / "config" / "chat_templates" / f"{self.plan['profile']}.jinja"
        if not template.exists():  # training must render text exactly as the server does
            with urllib.request.urlopen(f"http://127.0.0.1:{self.server()['port']}/props", timeout=30) as r:
                template.write_text(json.load(r)["chat_template"], encoding="utf-8")

    # -- 6
    def tools(self) -> None:
        if self.plan["opencode"] and not (BIN_DIR / "opencode").exists():
            if not shutil.which("npm"):
                self.note("OpenCode was not installed because Node.js/npm is missing. Install Node.js, then run "
                          f"`npm install -g --prefix ~/.local {self.cat['opencode_npm']}`")
            elif self.cmd(["npm", "install", "-g", "--prefix", str(BIN_DIR.parent), self.cat["opencode_npm"]], log_name="opencode") != 0:
                self.note(f"OpenCode could not be installed; see {RUN_DIR / 'opencode.log'}")
        shim = BIN_DIR / "local-llm"
        if not shim.exists():
            BIN_DIR.mkdir(parents=True, exist_ok=True)
            shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{REPO_ROOT / "scripts" / "serve.py"}" "$@"\n', encoding="utf-8")
            shim.chmod(0o755)
        if shutil.which("node") and self.cmd(["node", "kit/sync.mjs"], log_name="kit") != 0:
            self.note(f"The commands in kit/ were not synced; see {RUN_DIR / 'kit.log'}")

    # -- 7
    def server(self) -> dict[str, Any]:
        return serve.start(load_json(MACHINE)["launch"], timeout_sec=600)

    def bench(self, name: str, tasks: Path, thinking: str) -> dict[str, Any]:
        """One benchmark run; a finished one with the same name is reused when resuming."""
        out = RESULTS / f"{name}.json"
        if self.state.get("bench", {}).get(name) and out.exists():
            return self.state["bench"][name]
        port = self.server()["port"]
        total = sum(1 for ln in tasks.read_text(encoding="utf-8").splitlines() if ln.strip()) * self.plan["runs"]
        RESULTS.mkdir(parents=True, exist_ok=True)
        run_log = RESULTS / f"{name}.log"
        self.save(progress={"log": str(run_log), "total": total, "unit": "runs", "started": time.time()})
        guard = None
        with run_log.open("w") as fh:
            proc = subprocess.Popen(
                [sys.executable, "scripts/run_eval.py", "--backend", "openai", "--endpoint", f"http://127.0.0.1:{port}",
                 "--model", self.entry["alias"], "--context", "context", "--tasks", str(tasks), "--runs", str(self.plan["runs"]),
                 "--thinking", thinking, "--output", str(out)], cwd=REPO_ROOT, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            if self.hw["os"] == "Linux":
                tps = load_json(MACHINE)["tokens_per_sec"]
                guard = subprocess.Popen([sys.executable, "scripts/speed_guard.py", "--watch", str(proc.pid), "--min-tps", f"{tps * 0.4:.1f}",
                                          "--recovered-tps", f"{tps * 0.6:.1f}"], cwd=REPO_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            code = proc.wait()
        if guard:
            guard.terminate()
        self.save(progress=None)
        if code != 0:
            raise Blocked(f"benchmark {name} stopped with code {code}; see {run_log}")
        runs = json.loads(out.read_text(encoding="utf-8"))["runs"]
        solved = sum(1 for r in runs if r["strict_pass"])
        res = {"strict_pct": round(100 * solved / len(runs), 1),
               "min_per_solved": round(sum(r["duration_sec"] for r in runs) / 60 / solved, 2) if solved else None}
        self.state.setdefault("bench", {})[name] = res
        self.cmd([sys.executable, "scripts/results_log.py"], log_name="results_log")
        target = self.cat["target_strict_pct"]
        self.note(f"{name}: {res['strict_pct']}% strict pass" + (f", {res['min_per_solved']} min per solved task" if solved else "")
                  + ("" if res["strict_pct"] >= target else f". Below the {target}% target: check its work, and keep it to small tasks"))
        return res

    def tests(self) -> None:
        if self.cmd([sys.executable, "-m", "unittest", "discover", "-s", "tests"], log_name="unit_tests") != 0:
            raise Blocked(f"The project's own unit tests fail here; see {RUN_DIR / 'unit_tests.log'}")
        if self.cmd([sys.executable, "scripts/build_algo_ml.py"], log_name="build_algo_ml") != 0:
            raise Blocked(f"The benchmark tasks could not be built; see {RUN_DIR / 'build_algo_ml.log'}")
        port = self.server()["port"]
        smoke = [sys.executable, "scripts/run_eval.py", "--backend", "openai", "--endpoint", f"http://127.0.0.1:{port}",
                 "--model", self.entry["alias"], "--smoke"]
        if self.cmd(smoke, log_name="smoke") != 0:
            self.note(f"The smoke test failed: the model did not fix a one-line bug. See {RUN_DIR / 'smoke.log'}")
        name = f"setup_{self.plan['profile']}"
        self.bench(f"{name}_algoml_on", ALGO_TASKS, "on")
        if not self.repo_tasks():
            return
        on = self.bench(f"{name}_repos_on", REPO_TASKS, "on")
        off = self.bench(f"{name}_repos_off", REPO_TASKS, "off")
        self.bench(f"{name}_algoml_off", ALGO_TASKS, "off")
        choice = choose_thinking(self.state["bench"], name, self.cat["target_strict_pct"])
        machine = load_json(MACHINE)
        machine["launch"]["thinking"] = choice
        write_json(MACHINE, machine)
        self.note(f"Daily setting: thinking {choice} (your repos: {on['strict_pct']}% on, {off['strict_pct']}% off)")

    def repo_tasks(self) -> bool:
        """Tasks from the user's own repos. Without them thinking stays on, because easy tasks alone hide the accuracy it adds."""
        src = ready_sources()
        if not src["allowed"] and not src["held_out"]:
            self.note("No repos of yours were tested, so accuracy on your real work is not measured")
            return False
        if not REPO_TASKS.exists():
            self.cmd([sys.executable, "scripts/build_eval.py"], log_name="build_eval")
        if not REPO_TASKS.exists() or not REPO_TASKS.read_text(encoding="utf-8").strip():
            self.note(f"No usable tasks were found in your repos; see {RUN_DIR / 'build_eval.log'}")
            return False
        return True

    # -- 8
    def training(self) -> None:
        option = next(o for o in recommend_setup(self.hw, self.cat)["options"] if o["profile"] == self.plan["profile"])
        ok, why = training_outlook(option, self.plan["train"], ready_sources())
        if not ok:
            self.note(f"Training skipped: {why}")
            return
        name, bench = f"setup_{self.plan['profile']}", self.state["bench"]
        thinking = load_json(MACHINE)["launch"]["thinking"]
        before = {k: bench[f"{name}_{k}_{thinking}"]["strict_pct"] for k in ("repos", "algoml") if f"{name}_{k}_{thinking}" in bench}
        if "repos" not in before:
            self.note("Training skipped: without tasks from your repos an improvement could not be proven")
            return
        target = self.cat["target_strict_pct"]
        if self.plan["train"] == "auto" and min(before.values()) >= target:
            self.note(f"Training skipped: the model already meets the {target}% target")
            return
        gates = load_json(REPO_ROOT / "profiles" / f"{self.plan['profile']}.json")["gates"]
        data, py = REPO_ROOT / "data", sys.executable

        def step(args: list[str], log_name: str, env: dict[str, str] | None = None) -> None:
            self.save(progress={"step": log_name})
            log(f"training step: {log_name}")
            if self.cmd(args, log_name=log_name, env=env) != 0:
                raise Blocked(f"training stopped at '{log_name}'; see {RUN_DIR / (log_name + '.log')}")

        if not (data / "tasks.jsonl").exists():
            step([py, "scripts/build_tasks.py"], "build_tasks")
        if not (data / "train.jsonl").exists():
            port = self.server()["port"]
            step([py, "scripts/rollout.py", "--allow-local", "--attempts", "2", "--endpoint", f"http://127.0.0.1:{port}"], "rollout")
        rows = sum(1 for ln in (data / "train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
        if rows < gates["min_pilot_rows"]:
            self.note(f"Training skipped: {rows} verified examples, at least {gates['min_pilot_rows']} are needed. Add more repos with tests")
            return
        step([py, "scripts/validate_rows.py", "data/train.jsonl"], "validate_rows")
        venv = INSTALL_DIR / "train-venv"
        vpy = str(venv / "bin" / "python")
        if not (venv / "ready").exists():
            step([py, "-m", "venv", str(venv)], "venv")
            step([vpy, "-m", "pip", "install", "torch", "transformers", "peft", "accelerate", "jinja2", "gguf", "sentencepiece"], "pip")
            # Without this, Qwen3.5/3.6 linear-attention layers fall back to a very slow reference implementation.
            if self.cmd([vpy, "-m", "pip", "install", "flash-linear-attention"], log_name="pip_fla") != 0:
                self.note("flash-linear-attention could not be installed, so training will be much slower")
            (venv / "ready").touch()
        serve.stop()  # training needs the whole GPU
        out = REPO_ROOT / "runs" / "train" / self.plan["profile"]
        step([vpy, "scripts/train.py", "--dry-run"], "train_dry_run")
        step([vpy, "scripts/train.py", "--local", "--output-dir", str(out)], "train")
        src = INSTALL_DIR / f"llama.cpp-{self.plan['engine_version']}"
        if not src.exists():
            step(["git", "clone", "--depth", "1", "--branch", self.plan["engine_version"], "https://github.com/ggml-org/llama.cpp", str(src)], "converter")
        step(["bash", "scripts/export.sh", "--gguf-only", "--adapter", str(out / "best_adapter")], "export", {
            "PATH": f"{venv / 'bin'}:{self.engine_dir}:{os.environ['PATH']}", "LLAMA_CPP_DIR": str(src),
            "LD_LIBRARY_PATH": str(self.engine_dir), "WORK_DIR": str(out / "export")})
        machine = load_json(MACHINE)
        original = dict(machine["launch"])
        machine["launch"] = {**original, "model_path": str(out / "export" / "model-Q4_K_M.gguf")}
        write_json(MACHINE, machine)
        shipped = False
        try:
            tuned = {k: self.bench(f"{name}_tuned_{k}", REPO_TASKS if k == "repos" else ALGO_TASKS, thinking)["strict_pct"] for k in before}
            shipped = ships(before, tuned, gates["ship_gain_points"])
            self.note(f"Tuned model: {tuned} against {before}. " + ("Now the daily model" if shipped else "Not better enough, so the original stays"))
        finally:
            if not shipped:
                machine["launch"] = original
                write_json(MACHINE, machine)

    # -- 9
    def finish(self) -> None:
        """Hand over to the gateway only now, so nothing can unload a model during the tests."""
        serve.sync_opencode(OPENCODE_CFG, gateway.ensure(), gateway.configured_models())
        self.server()
        self.note(f"Usage dashboard: http://127.0.0.1:{gateway.PORT}/ (or `local-llm dashboard`)")


STAGES = ["preflight", "engine", "ollama", "model", "tune", "tools", "tests", "training", "finish"]


def choose_thinking(bench: dict[str, dict[str, Any]], name: str, target: float) -> str:
    """Fastest mode that meets the target on every task set; otherwise the more accurate one."""
    worst = {m: min(bench[f"{name}_{k}_{m}"]["strict_pct"] for k in ("repos", "algoml")) for m in ("on", "off")}
    good = [m for m in worst if worst[m] >= target]
    if good:
        return min(good, key=lambda m: bench[f"{name}_repos_{m}"]["min_per_solved"])
    return max(worst, key=lambda m: worst[m])


def ships(before: dict[str, float], after: dict[str, float], gain: float) -> bool:
    """Ship a tuned model only if the repo score rises by `gain` points and no set drops by more than 5."""
    return after["repos"] - before["repos"] >= gain and all(after[k] >= before[k] - 5 for k in before)


def execute(run: Run) -> int:
    run.save(pid=os.getpid(), blocked=None, finished=None)
    for name in STAGES:
        if run.state["stages"].get(name) == "done":
            continue
        run.state["stages"][name] = "running"
        run.save(progress=None)
        log(f"stage {name}")
        try:
            getattr(run, name)()
        except Exception as exc:
            run.state["stages"][name] = "blocked"
            run.save(blocked=str(exc), pid=None, progress=None)
            log(f"BLOCKED at {name}: {exc}")
            return 1
        run.state["stages"][name] = "done"
        run.save()
    run.save(finished=time.strftime("%F %T"), pid=None)
    log("all stages done")
    return 0


# ---------------------------------------------------------------- commands

def alive(state: dict[str, Any]) -> bool:
    if not state.get("pid"):
        return False
    out = subprocess.run(["ps", "-o", "command=", "-p", str(state["pid"])], capture_output=True, text=True).stdout
    return "autosetup.py" in out


def keep_awake(argv: list[str]) -> list[str]:
    """Wrap a command so the machine does not sleep while it runs; needs no sudo."""
    if sys.platform == "darwin":
        return ["caffeinate", "-ims", *argv]
    wrap = ["systemd-inhibit", "--what=idle:sleep:handle-lid-switch", "--mode=block", "--who=local-llm", "--why=model setup and tests"]
    if shutil.which("systemd-inhibit") and subprocess.run([*wrap, "true"], capture_output=True, stdin=subprocess.DEVNULL).returncode == 0:
        return [*wrap, *argv]
    log("warning: could not block sleep; keep the lid open and disable automatic suspend")
    return argv


def eta_text(progress: dict[str, Any]) -> str:
    if progress.get("step"):
        return progress["step"]
    if progress["unit"] == "bytes":
        left = (progress["total"] - progress["done"]) / max(1.0, progress["per_sec"])
        return (f"{progress['done'] / 1e9:.1f} of {progress['total'] / 1e9:.1f} GB at {progress['per_sec'] / 1e6:.1f} MB/s, "
                f"about {left / 60:.0f} min left for this file")
    try:
        done = sum(1 for ln in Path(progress["log"]).read_text(encoding="utf-8").splitlines() if "turns=" in ln)
    except OSError:
        done = 0
    if not done:
        return f"0 of {progress['total']} runs, no ETA yet"
    left = (time.time() - progress["started"]) / done * (progress["total"] - done)
    return f"{done} of {progress['total']} runs, about {left / 60:.0f} min left for this test"


def status_text() -> str:
    state, machine = load_json(STATE), load_json(MACHINE)
    if machine.get("adopted"):
        return "This machine was set up by hand and marked as done."
    if not state:
        return f"Plan {machine['plan']['id']} is waiting for approval." if machine.get("plan") else "Not set up. Run: python3 scripts/autosetup.py propose"
    out = [f"{name}: {state['stages'].get(name, 'waiting')}" for name in STAGES]
    if state.get("progress") and alive(state):
        out.append(f"Now: {eta_text(state['progress'])}")
    if state.get("finished"):
        out.append(f"Finished {state['finished']}")
    elif state.get("blocked"):
        out.append(f"Stopped: {state['blocked']}\nAfter fixing it, resume with: python3 scripts/autosetup.py run")
    elif not alive(state):
        out.append("Interrupted. Resume with: python3 scripts/autosetup.py run")
    return "\n".join(out + [f"- {n}" for n in state.get("notes", [])])


def hook_text() -> str:
    """What an agent should know when a session starts here. Silent once setup is finished."""
    try:
        hw = detect_hardware()
        machine, state = load_json(MACHINE), load_json(STATE)
        same = machine.get("fingerprint") == fingerprint(hw)
        if same and (machine.get("adopted") or state.get("finished")):
            return ""
        if same and state:
            return "Local LLM setup is in progress on this machine. Tell the user its state in one or two lines:\n" + status_text()
        return (f"This project is not set up on this machine yet (found: {hw['cpu_name']}, {hw['ram_gb']} GB RAM, {hw['gpu_name'] if hw['vram_mb'] else 'no supported GPU'}). "
                "In your first reply, offer to set it up: follow the setup-local-llm skill, starting with "
                "`python3 scripts/autosetup.py propose`, which only detects and prints a plan. Install and download nothing until the user approves it.")
    except Exception as exc:  # a broken hook must never block a session
        return f"Local LLM setup check failed: {exc}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("propose")
    p.add_argument("--model")
    p.add_argument("--train", choices=("auto", "always", "never"), default="auto")
    p.add_argument("--no-ollama", action="store_true")
    p.add_argument("--second", metavar="PROFILE", default="auto", help="second model to switch to (default: the next smaller one that fits)")
    p.add_argument("--no-second", action="store_true")
    p.add_argument("--runs", type=int, default=3)
    r = sub.add_parser("run")
    r.add_argument("--approve", metavar="ID")
    r.add_argument("--foreground", action="store_true")
    for name in ("status", "adopt", "hook"):
        sub.add_parser(name)
    args = parser.parse_args(argv)

    if args.cmd == "hook":
        text = hook_text()
        if text:
            print(text)
        return 0
    if args.cmd == "status":
        print(status_text())
        return 0
    hw, cat = detect_hardware(), load_catalogue()
    if args.cmd == "adopt":
        write_json(MACHINE, {"fingerprint": fingerprint(hw), "adopted": True, "hardware": hw})
        print("Marked as already set up. Nothing was installed or changed.")
        return 0

    machine, state = load_json(MACHINE), load_json(STATE)
    if alive(state):
        print("A setup run is already active.\n" + status_text())
        return 1
    if args.cmd == "propose":
        try:
            plan = build_plan(hw, cat, model=args.model, train=args.train, ollama=not args.no_ollama, runs=args.runs,
                              second=None if args.no_second else args.second)
        except Blocked as exc:
            print(f"BLOCKED: {exc}")
            return 2
        write_json(MACHINE, {"fingerprint": plan["fingerprint"], "hardware": hw, "plan": plan, "label": plan["label"]})
        text = render_plan(plan, hw, cat)
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        (RUN_DIR / "PLAN.md").write_text(text + "\n", encoding="utf-8")
        print(text + f"\n\nAfter the user approves: python3 scripts/autosetup.py run --approve {plan['id']}")
        return 0

    plan = machine.get("plan")
    if not plan or machine.get("fingerprint") != fingerprint(hw):
        print("BLOCKED: no plan for this machine. Run: python3 scripts/autosetup.py propose")
        return 2
    if args.approve:
        if args.approve != plan["id"]:
            print(f"BLOCKED: plan {args.approve} is not the current plan ({plan['id']}). Show the user the current plan first.")
            return 2
        machine["approved"] = {"id": plan["id"], "at": time.strftime("%F %T")}
        write_json(MACHINE, machine)
    if machine.get("approved", {}).get("id") != plan["id"]:
        print(f"BLOCKED: plan {plan['id']} has not been approved by the user.")
        return 2
    if args.foreground:
        return execute(Run(plan, hw, cat))
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    with RUN_LOG.open("a") as out:
        subprocess.Popen(keep_awake([sys.executable, str(Path(__file__).resolve()), "run", "--foreground"]), cwd=REPO_ROOT,
                         stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    print(f"Started in the background; it keeps going if this session closes. Log: {RUN_LOG}\nCheck with: python3 scripts/autosetup.py status")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
