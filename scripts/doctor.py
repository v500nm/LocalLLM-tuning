"""Cross-platform hardware, environment, repo, and workstyle audit for localLlm-tuning."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _run_quiet(args: list[str]) -> str:
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=5)
        return proc.stdout.strip() if proc.returncode == 0 else ""
    except Exception:
        return ""


def _amd_vram_mb() -> int:
    sizes = []
    for f in Path("/sys/class/drm").glob("card*/device/mem_info_vram_total"):
        try:
            sizes.append(int(f.read_text()) // 1024**2)
        except (OSError, ValueError):
            continue
    return max(sizes, default=0)


def _is_laptop(os_name: str) -> bool:
    if os_name == "Darwin":
        return "MacBook" in _run_quiet(["sysctl", "-n", "hw.model"]) or "Battery" in _run_quiet(["pmset", "-g", "batt"])
    return any(Path("/sys/class/power_supply").glob("BAT*"))


def detect_hardware() -> dict[str, Any]:
    """Detect OS, CPU, RAM (GiB), GPU, VRAM, laptop/WSL status and free disk space."""
    os_name = platform.system()
    arch = platform.machine()
    threads = os.cpu_count() or 1
    ram_gb, cpu_name, cores = 0.0, platform.processor() or arch, threads
    if os_name == "Linux":
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                ram_gb = round(int(line.split()[1]) / 1024**2, 1)
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu_name = line.split(":", 1)[1].strip()
                break
        ids = {ln for ln in _run_quiet(["lscpu", "-p=Core,Socket"]).splitlines() if ln and not ln.startswith("#")}
        cores = len(ids) or threads
    elif os_name == "Darwin":
        raw = _run_quiet(["sysctl", "-n", "hw.memsize"])
        ram_gb = round(int(raw) / 1024**3, 1) if raw.isdigit() else 0.0
        cpu_name = _run_quiet(["sysctl", "-n", "machdep.cpu.brand_string"]) or cpu_name
        perf = _run_quiet(["sysctl", "-n", "hw.perflevel0.physicalcpu"])
        cores = int(perf) if perf.isdigit() else threads
    elif os_name == "Windows":
        raw = _run_quiet(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"])
        ram_gb = round(int(raw) / 1024**3, 1) if raw.isdigit() else 0.0

    gpu_name, vram_mb, backend, driver = "none", 0, "cpu", 0
    nv_out = _run_quiet(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])
    if nv_out:
        parts = [p.strip() for p in nv_out.splitlines()[0].split(",")]
        try:
            gpu_name, vram_mb, driver, backend = parts[0], int(float(parts[1])), int(parts[2].split(".")[0]), "cuda"
        except (ValueError, IndexError):
            pass
    elif os_name == "Darwin" and arch == "arm64":
        gpu_name, vram_mb, backend = "Apple Silicon (unified memory)", int(ram_gb * 1024 * 0.75), "metal"
    elif os_name == "Linux" and _amd_vram_mb() >= 1900:
        gpu_name, vram_mb, backend = "AMD GPU", _amd_vram_mb(), "vulkan"

    return {
        "os": os_name,
        "arch": arch,
        "wsl": "microsoft" in platform.release().lower(),
        "laptop": _is_laptop(os_name),
        "cpu_name": cpu_name,
        "cpu_threads": threads,
        "cpu_cores": cores,
        "ram_gb": ram_gb,
        "gpu_name": gpu_name,
        "gpu_backend": backend,
        "gpu_driver": driver,
        "vram_mb": vram_mb,
        "free_disk_gb": round(shutil.disk_usage(Path.home()).free / 1024**3, 1),
    }


def detect_tools() -> dict[str, bool]:
    """Check availability of required CLI/build tools."""
    tools = ("python3", "python", "node", "npm", "git", "bwrap", "zstd", "ollama", "opencode", "claude")
    return {t: shutil.which(t) is not None for t in tools}


def audit_sources(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Inspect config/sources.local.json (or example) without reading excluded folders."""
    local_cfg = repo_root / "config" / "sources.local.json"
    example_cfg = repo_root / "config" / "sources.example.json"
    target = local_cfg if local_cfg.is_file() else example_cfg
    if not target.is_file():
        return {"config_file": None, "allowed_ready": [], "allowed_missing": [], "held_out_ready": [], "held_out_missing": [], "gpu_budget": 0}

    data = json.loads(target.read_text(encoding="utf-8"))
    out: dict[str, Any] = {
        "config_file": str(target.relative_to(repo_root)),
        "is_local": local_cfg.is_file(),
        "allowed_ready": [],
        "allowed_missing": [],
        "held_out_ready": [],
        "held_out_missing": [],
        "gpu_budget": data.get("gpu_budget", 0),
    }
    for entry in data.get("allowed", []):
        p = Path(entry["path"])
        (out["allowed_ready"] if p.exists() else out["allowed_missing"]).append(entry["path"])
    for entry in data.get("held_out", []):
        p = Path(entry["path"])
        (out["held_out_ready"] if p.exists() else out["held_out_missing"]).append(entry["path"])
    return out


def load_catalogue(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    return json.loads((repo_root / "config" / "models.json").read_text(encoding="utf-8"))


def fit_for(model: dict[str, Any], hw: dict[str, Any]) -> dict[str, Any] | None:
    """The first way this model fits the hardware, or None."""
    vram, unified = hw["vram_mb"] / 1024, hw["os"] == "Darwin" and hw["arch"] == "arm64"
    for fit in model["fits"]:
        if (fit["mode"] == "unified") != unified or hw["ram_gb"] < fit["min_ram_gb"]:
            continue
        if vram >= fit.get("min_vram_gb", 0):
            return fit
    return None


def recommend_setup(hw: dict[str, Any], catalogue: dict[str, Any] | None = None) -> dict[str, Any]:
    """Catalogue models that fit this hardware, best first. The catalogue is ordered by capability."""
    cat = catalogue or load_catalogue()
    options = []
    for model in cat["models"]:
        fit = fit_for(model, hw)
        if fit:
            profile = json.loads((REPO_ROOT / "profiles" / f"{model['profile']}.json").read_text(encoding="utf-8"))
            need = float(profile["gpu"]["min_vram_gb"])
            options.append({
                "profile": model["profile"], "label": model["label"], "mode": fit["mode"], "ctx": fit["ctx"],
                "download_gb": round(model["file"]["size"] / 1e9, 1), "measured": model["measured"],
                "train_min_vram_gb": need,
                "can_finetune_locally": hw.get("gpu_backend") == "cuda" and hw["vram_mb"] / 1024 >= need,
            })
    return {"options": options, "best": options[0] if options else None}


def run_doctor(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Run full environment, repo, workstyle, and hardware recommendation audit."""
    hw = detect_hardware()
    tools = detect_tools()
    sources = audit_sources(repo_root)
    rec = recommend_setup(hw)
    workstyle_present = (repo_root / "docs" / "WORKSTYLE.md").is_file()
    return {
        "hardware": hw,
        "tools": tools,
        "sources": sources,
        "recommendation": rec,
        "workstyle_present": workstyle_present,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit hardware, tools, repos, and recommend local LLM setup.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = parser.parse_args(argv)

    report = run_doctor()
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    hw = report["hardware"]
    rec = report["recommendation"]
    src = report["sources"]
    missing_tools = [k for k, v in report["tools"].items() if not v]

    print(f"OS: {hw['os']} ({hw['arch']}{', WSL' if hw['wsl'] else ''}) | {hw['cpu_name']}, {hw['cpu_cores']} cores | RAM: {hw['ram_gb']} GB | Disk free: {hw['free_disk_gb']} GB")
    print(f"GPU: {hw['gpu_name']} ({hw['vram_mb']} MiB VRAM, {hw['gpu_backend']})")
    for i, opt in enumerate(rec["options"]):
        print(f"{'Recommended' if i == 0 else 'Alternative'}: {opt['label']}, {opt['mode']} mode, {opt['ctx']} context, {opt['download_gb']} GB download")
    if not rec["options"]:
        print("No catalogue model fits this machine.")
    print(f"Missing tools: {', '.join(missing_tools) if missing_tools else 'none'}")
    print(f"Sources ({src.get('config_file')}): allowed_ready={len(src['allowed_ready'])}, allowed_missing={len(src['allowed_missing'])}, held_out_ready={len(src['held_out_ready'])}, gpu_budget={src['gpu_budget']}")
    print("Next: python3 scripts/autosetup.py propose")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
