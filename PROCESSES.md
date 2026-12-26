# Processes & Engineering Log (`localLlm-tuning`)

Chronological record of every process, optimization, benchmark, and fix completed so far.

## 1. Initial Audit & Hardware Reality Check
- Inspected `PLAN.md`, `config/active.json`, `profiles/qwen3-coder-30b.json`, `config/sources.local.json`, and `docs/WORKSTYLE.md`.
- Verified local hardware: **HP Victus 15**, Intel Core i5-12450H, **32 GB DDR4-3200**, **NVIDIA RTX 2050 (4 GB VRAM, `sm_86`)**, `prime-select: on-demand`.
- Mapped local source repos under `/home/armaan/Adnan/Projects/` (`ourCloset`, `finXpense`, `gitQL`) and kept excluded/shared folders protected in `config/sources.local.json`.
- Removed unused `qwen2.5-coder:3b` from Ollama (`ollama rm qwen2.5-coder:3b`).

## 2. Core Pipeline Implementation (`Steps 1–8`)
- **Step 1 (`scripts/guard.py`, `tests/test_guard.py`):** Built symlink-resolving allowlist guard with Windows/POSIX path support and prefix-trick protection.
- **Step 2 (`scripts/scrub.py`, `scripts/validate_rows.py`, `tests/test_rows.py`):** Built credential detector (keys, JWTs, connection strings, PEMs), PII placeholder scrubber (`<EMAIL>`, `<PHONE>` preserving ISO dates), and Section 3 schema + 7-reject-rule validator.
- **Steps 3–8 (`scripts/common.py`, `build_eval.py`, `run_eval.py`, `build_tasks.py`, `export.sh`, `Modelfile`, `rollout.py`, `train.py`, `tests/test_pipeline.py`):**
  - Built disposable git-clone harness (`PYTHONDONTWRITEBYTECODE=1`, `CI=true`, `npm_config_yes=false`, safe `TimeoutExpired` bytes decoding, `runs/dep_cache` `node_modules` symlinking).
  - Pre-cached `npm ci` in `runs/dep_cache/` for `ourCloset` (52/52 vitest files passing) and `finXpense` (33/35 passing).
  - Verified `26/26` Python unit tests, `4/4` Node kit tests, `bash -n scripts/export.sh`, and a real `ourCloset` (`hlc.ts`) `rollout.py --allow-local -> validate_rows.py -> train.py --dry-run` recovery trajectory (`2557` tokens: `460` `[TRAIN]`, `2097` `[MASKED]`).

## 3. CUDA `llama.cpp` Build & MoE Offloading Optimization
- Installed `cmake` (`4.2.3`), `nvidia-cuda-toolkit` (`nvcc 12.4.131`), and `libcurl4-openssl-dev`.
- Cloned and compiled `~/llama.cpp` with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86` (`llama-server` and `llama-quantize`).
- Reused the existing `18G` Ollama GGUF blob via symlink (`~/models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf`) and downloaded `Qwen3.6-35B-A3B-UD-Q4_K_S.gguf` (`20G`) from Hugging Face (`Apache-2.0`).
- Tuned threads (`-t 8` beat `-t 6` on `tg`: `23.50–23.80` vs `22.33–22.79 tok/s`).
- Stretched single-slot (`-np 1`) context windows in `4 GB` VRAM (`-fa on -ctk q8_0 -ctv q8_0`):
  - **`executor`** (`Qwen3-Coder-30B-A3B-Instruct`, `--n-cpu-moe 48`): `40,960` daily (`23.84 tok/s` `tg`, `3258 MiB` VRAM); `49,152` max tested (`18.55 tok/s` `tg`, `3692 MiB` VRAM).
  - **`planner`** (`Qwen3.6-35B-A3B`, `--n-cpu-moe 40`): `81,920` daily (`21.60–23.89 tok/s` `tg`, `242.5 tok/s` `pp` at `4,179` tok, `3478 MiB` peak VRAM); `98,304` max tested (`3670 MiB` VRAM).
  - Discovered and fixed `planner`'s 5,956-token thinking loop timeout by adding **`--reasoning-budget 1536 --no-reasoning-preserve`**.

## 4. CLI, GUI, Dev-Kit & Unattended Session Loop
- Configured `~/.config/opencode/opencode.json` with `Executor` (`40960` ctx) and `Planner` (`81920` ctx), dynamic port migration (`8080..8179`) in `~/start-coder-30b.sh`, and post-`/health` config sync.
- Created `~/.local/bin/addy` (`planner|executor|loop|status|stop`), `~/.local/bin/addy-gui` (`llama.cpp` chat UI default, `--opencode` for OpenCode Web GUI), and `~/.local/bin/addy-loop` (25% / 50% / 75% `.addy-context.md` checkpoints + 85% auto-rollover to fresh OpenCode sessions).
- Added `/autopilot`, `/btw`, `/clear`, and `/setup-local-llm` in `kit/` and updated `kit/sync.mjs` to emit `.opencode/commands/` and `.opencode/skills/` (plus `--global-opencode`).

## 5. Benchmarks & Fixes
- **6-task `bug_injection` run (`ourCloset` + `finXpense`):** `planner` (`80K`) **5/6 (`83.33%`, `148.1s` mean, `2` invalid tool calls)** vs `executor` (`48K`) **2/6 (`33.33%`, `71.9s` mean, `0` invalid tool calls)**.
- **Leak fixes:** Closed `mutated_files` diff leak (baseline commit) and git history/origin leak (single orphan commit, remotes/tags/reflog stripped) in `scripts/run_eval.py`, plus `git status --porcelain -uall` for untracked directories.
- **10 real-commit tasks (`eval/tasks_10.jsonl`, verified `before=1` -> `after=0`):**
  - `v1` (`executor` `40K`): `0/10` (`8` `false_pass_claim` caused by `step-executor.md` numbered-list confusion + `VERIFY:` header false positive).
  - `v2` (after fixing `kit/agents/step-executor.md` + `run_eval.py`): **`2/10` (`20.0%`, `0` false pass claims, `0` invalid tool calls, `105.45s` mean)**.

## 6. Self-Sufficiency & Cross-Platform Onboarding
- Added `scripts/doctor.py` (OS/CPU/RAM/GPU/tools/repos/workstyle audit + hardware-matched model recommendations) and `scripts/bootstrap.py` (cross-platform Windows/macOS/Linux setup with `--apply` approval gate).
