# Changelog

All notable engineering additions, safeguards, and verified checks in `localLlm-tuning`.

## [2026-12-26] — Autonomous setup on any machine

### Added
- `scripts/autosetup.py`: detects the hardware, proposes a pinned model and plan, and after one approval downloads, configures, tests and (where possible) trains unattended. Resumable, with a live ETA.
- `scripts/serve.py`: portable server control, installed as `local-llm` on new machines.
- `scripts/share.py`: copy for other people without results, transcripts or private names.
- `scripts/gateway.py`, `scripts/dashboard.html`: switch models inside one session, and a local usage dashboard.
- `config/models.json`: model, llama.cpp and Ollama downloads pinned by revision, size and SHA-256.
- `.claude/settings.json`: session-start hook that offers the setup on a new machine.
- `tests/test_autosetup.py`, `tests/test_gateway.py`: 22 tests.

### Changed
- `doctor.py` recommends from the catalogue and no longer suggests the removed 30B.
- `speed_guard.py` thresholds follow the machine's measured speed; it restarts only a server that `serve.py` started.
- `rollout.py` resumes after a stop. `train.py --local` allows free training on the machine's own GPU. `export.sh --gguf-only` skips Ollama. The sandbox has a macOS version.

### Removed
- `scripts/bootstrap.py`, replaced by `autosetup.py`.

## [2026-12-23] — Full Pipeline Tooling, Safeguards, and Offline Verification

### Added
- **Step 1 (`scripts/guard.py`, `tests/test_guard.py`):**
  - Source allowlist enforcement backed by `config/sources.local.json`.
  - Resolves symlinks (`os.path.realpath`), normalizes Windows drive paths cleanly on Linux without CWD leakage, blocks `excluded`, `held_out`, and `not_ready` folders (even when nested inside an allowed directory), and prevents prefix-matching false positives.
- **Step 2 (`scripts/scrub.py`, `scripts/validate_rows.py`, `tests/test_rows.py`):**
  - Secret scanner detecting private keys, JWTs, AWS/GitHub/Slack/Google/HuggingFace/sk- API keys, Bearer tokens, DB connection strings with passwords, and generic secret assignments.
  - PII scrubber replacing emails (`<EMAIL>`) and phone numbers (`<PHONE>`) while preserving ISO dates (`YYYY-MM-DD`); drops any row containing credentials.
  - Training row validator enforcing Section 3 schema, profile-driven `model.hf_id` generator checks (rejecting unknown, `auto/*`, and proprietary models), repo allowlist/held-out checks, per-turn `train` masking constraints, and all 7 reject rules (editing/skipping tests, weakening assertions, unlisted file edits, unverified pass claims, secrets, unknown generators, held-out repos).
- **Shared Harness & Safety Helpers (`scripts/common.py`):**
  - Reads active profile dynamically from `config/active.json` -> `profiles/<active>.json` (zero hardcoded model/training constants).
  - Creates disposable `git clone --no-hardlinks` workspaces (`disposable_clone`) so original repos are never touched.
  - Runs checks in scrubbed environments (`clean_env=True`) with `PYTHONDONTWRITEBYTECODE=1` to eliminate stale `.pyc` same-second mtime/size false passes across rapid `git checkout` transitions.
  - Provides consistent `OPENCODE_TOOLS` schema, `truncate_tool_output`, and `build_executor_system_prompt` (injecting `kit/agents/step-executor.md` and per-repo `AGENTS.md`/`CLAUDE.md` rules).
- **Step 3 (`scripts/build_eval.py`):**
  - Extracts `eval/tasks.jsonl` (~2/3 `held_out`, ~1/3 module-isolated `allowed`) by verifying each task fails before and passes after the reference commit, writes `eval/REVIEW.md`, and checks zero module/commit overlap with `data/tasks.jsonl`.
- **Step 4 (`scripts/run_eval.py`):**
  - Executes baseline and context-fixed evaluations against Ollama `/api/chat` in disposable clones using `OPENCODE_TOOLS`, tracks pass rate, scope violations, false pass claims, invalid tool calls, and failure cause groups, plus `--smoke` and `--compare`.
- **Step 5 (`scripts/build_tasks.py`):**
  - Generates training tasks via commit replay and small bug injection inside `guard.check_path`-verified disposable clones, excluding banned eval modules, deduplicating near-duplicates across versions (e.g., `GitQL/gitQL_v1..v3`), enforcing the 35% per-repo cap, and validating `--check`.
- **Step 6 (`scripts/export.sh`, `Modelfile`):**
  - Profile-driven export script supporting `--roundtrip` (untuned HF model -> GGUF -> quantize -> Ollama `tuning-roundtrip`) and `--adapter <dir>` (LoRA merge -> GGUF -> `model.ollama_tuned`), copying `TEMPLATE` and `PARAMETER` lines from `ollama show --modelfile <model.ollama_base>`.
- **Step 7 (`scripts/rollout.py`):**
  - Queries pinned `model.hf_id` on an OpenAI-compatible GPU endpoint in credential-free disposable clones, masks failed turns (`train: false`) while preserving passing/recovery turns (`train: true`) for `recover_check`, enforces `scrub_row` + `validate_row`, keeps at most 2 shorter passing solutions per task, and writes `data/train.jsonl` + `data/REPORT.md`. Blocks when `gpu_budget <= 0` unless `--allow-local` is set.
- **Step 8 (`scripts/train.py`):**
  - Implements 10% `(repo, module)`-grouped validation splits (no random module leakage), 90th-percentile sequence-length filtering (drops outliers rather than truncating final fixes), strict per-turn `-100` label masking on `system`/`user`/`tool`/`train:false` turns, MoE `router` parameter freezing, `bf16` LoRA setup from profile settings, VRAM & `gpu_budget` safety gates, and `--dry-run` token-mask inspection.
- **End-to-end offline tests (`tests/test_pipeline.py`):**
  - Verifies Steps 3–8 tooling on disposable git repos with mocked Ollama/inference/tokenizer calls, including dry-run loss-mask verification and budget gating.

### Improvements Found & Fixed During Testing
1. **Phone scrubbing regex:** Updated `_PHONE_RE` in `scripts/scrub.py` to match international hyphenated numbers (e.g. `+91 98765-43210`) without matching ISO dates (`2026-12-23`).
2. **Same-second `.pyc` cache bug:** Discovered during `tests/test_pipeline.py` that switching commits via `git checkout` on same-length Python files within 1 second caused Python to reuse stale `.pyc` bytecode; fixed globally in `scripts/common.py` (`PYTHONDONTWRITEBYTECODE=1`).

### Verified Checks
- `python3 -m unittest tests.test_guard tests.test_rows tests.test_pipeline -v` — **26 tests, OK**
- `node --test kit/sync.test.mjs` — **4 tests, pass**
- `bash -n scripts/export.sh` — **exit 0**

### Local `llama.cpp` MoE Inference & OpenCode Optimization
- **CUDA `llama.cpp` build (`~/llama.cpp`):** Built `llama-server` and `llama-quantize` with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86` (`nvcc 12.4.131`, `cmake 4.2.3`) targeting the RTX 2050 (`sm_86`).
- **Zero-copy GGUF reuse (`~/models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf`):** Symlinked the existing 18 GB Ollama GGUF v3 blob rather than re-downloading.
- **Expert-only CPU offloading (`~/start-coder-30b.sh`):** Offloads 48 MoE expert layers to 32 GB DDR4 (`--n-cpu-moe 48`) while keeping attention layers and `q8_0` KV cache (`-c 16384 -fa on -ctk q8_0 -ctv q8_0 -ngl 99`) on the 4 GB RTX 2050 (**2010 MiB / 4096 MiB** VRAM after OpenCode test).
- **Thread tuning (`-t 8` vs `-t 6`):** `-t 8` beat `-t 6` on token generation (`tg`: `23.50`–`23.80 tok/s` vs `22.33`–`22.79 tok/s`; `pp`: `20.73`–`21.84 tok/s`).
- **OpenCode wiring (`~/.config/opencode/opencode.json`):** Configured `llama-cpp/qwen3-coder-30b` at `http://127.0.0.1:8080/v1` as default; verified end-to-end with `opencode run --standalone "Reply with OK only."`.
- **Dynamic port migration & VRAM guard (`~/start-coder-30b.sh`):** Scans from `8080` (`8080..8179` + ephemeral fallback) to pick the first bindable port, waits for `/health` before syncing `~/.config/opencode/opencode.json` `baseURL`, and reuses an already-healthy instance (`/tmp/coder-30b-server.json`) to prevent duplicate-instance VRAM OOMs on the 4 GB RTX 2050.
- **Nonstop `PLAN.md` dev-kit commands (`kit/`):** Added `/autopilot`, `/btw`, and `/clear` skills/commands, tightened `/next-step` and `step-executor` for 30B token efficiency + 3-fail escalation, and updated `kit/sync.mjs` + `kit/sync.test.mjs` to emit `.opencode/commands/` and `.opencode/skills/` (plus `--global-opencode` for `~/.config/opencode/`).
- **CLI & GUI launchers (`~/.local/bin/addy`, `~/.local/bin/addy-gui`):** `addy` auto-starts `~/start-coder-30b.sh` (`setsid -f`) if needed and launches OpenCode in the current directory; `addy-gui` opens the `llama.cpp` chat web UI by default (`--opencode` opens the OpenCode web GUI). Elected 2-tier setup verified live (renamed `opus` -> `planner`, `sonnet` -> `executor`): `executor` default (`Qwen3-Coder-30B-A3B-Instruct` at `-np 1 -c 40960`: `49.62 tok/s` `pp`, `23.84 tok/s` `tg`, `3258 MiB` VRAM) and `planner` (`Qwen3.6-35B-A3B-UD-Q4_K_S` at `-np 1 -c 81920 --reasoning-budget 1536 --no-reasoning-preserve`: `50.78–242.5 tok/s` `pp`, `22.0–23.9 tok/s` `tg`, `3478 MiB` peak VRAM; stretched up to `98304` `96K` at `3670 MiB`).
- **Real codebase benchmark & rollout verification (`runs/local_bench/`):**
  - Updated `scripts/common.py` (`disposable_clone` symlinks `runs/dep_cache/<repo>/node_modules` with `.git/info/exclude`, `PYTHONDONTWRITEBYTECODE=1`, `CI=true`, `npm_config_yes=false`, safe `TimeoutExpired` bytes decoding), `scripts/build_tasks.py` (matches per-file unit tests for fast scoped `vitest` verification), and `scripts/run_eval.py` (`--backend openai`, `max_tokens: 4096`, graceful per-task timeout).
  - Extracted 6 verified coding tasks from `ourCloset` and `finXpense` and benchmarked both models: `planner` (`80K`) passed **5/6 (`83.33%`)** vs `executor` (`48K`) **2/6 (`33.33%`)** (`+50.0` points, `0` scope violations, `0` false pass claims).
  - Verified full local `Step 5 -> Step 7 (rollout.py --allow-local) -> validate_rows.py -> Step 8 (train.py --dry-run)` loop on a real `ourCloset` recovery trajectory (`2557` tokens, `460` `[TRAIN]`, `2097` `[MASKED]`).
- **Export & guard updates:** Updated `scripts/export.sh` to preserve `RENDERER`/`PARSER` directives from `ollama show --modelfile`, updated `tests/test_guard.py` to test `config/sources.local.json` dynamically without hardcoded private paths, and aligned `config/sources.local.json` with `/home/armaan/Adnan/Projects/...`.
