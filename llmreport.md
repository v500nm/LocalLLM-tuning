# Detailed Local LLM & Tuning Report (`HP Victus 15`)

Updated: 2026-12-24 · Project: `localLlm-tuning`

---

## 1. Hardware & Inference Engine

| Component | Spec / Configuration |
|---|---|
| **Laptop** | HP Victus 15 (Ubuntu Linux) |
| **CPU** | Intel Core i5-12450H (4 P-cores / 8 threads + 4 E-cores) |
| **RAM** | 32 GB dual-channel DDR4-3200 (`~30 GiB` usable) |
| **GPU** | NVIDIA GeForce RTX 2050 (`4096 MiB` total / `~3792 MiB` usable, Ampere `sm_86`, `prime-select: on-demand`) |
| **Engine** | `llama.cpp` built from source at `~/llama.cpp` with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86` (`nvcc 12.4.131`, `cmake 4.2.3`) |
| **Binaries** | `~/llama.cpp/build/bin/llama-server`, `~/llama.cpp/build/bin/llama-quantize` |
| **Strategy** | Expert-only CPU offloading (`--n-cpu-moe` + `-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -np 1 -t 8 -b 2048 -ub 768 --jinja`) |

### Why `--n-cpu-moe` works on 4 GB VRAM + 32 GB RAM
- Out of an 18–20 GB sparse MoE GGUF, ~16.5–18 GB is MoE expert weights and ~1.5–2 GB is dense attention/embeddings.
- **`--n-cpu-moe`** keeps all MoE expert layers in 32 GB DDR4 RAM (`mmap`-backed) while keeping attention layers, Flash Attention, and quantized `q8_0` KV cache on the RTX 2050.
- Moving KV cache to RAM (`-nkvo`) was rejected for daily use because reading KV from DDR4 on every token across all attention layers slows generation and loses fast local Flash Attention access.
- **Why Ubuntu System Monitor looks misleading:**
  - `gnome-system-monitor` has no NVIDIA GPU/VRAM tab — use `watch -n 1 nvidia-smi` (or `nvtop`).
  - `llama-server` uses `mmap()`, which Linux counts under reclaimable `buff/cache` (`~22 GiB`), so System Monitor shows only non-cache memory (`~6.6–10 GB`) instead of the full resident model (`~18–21 GiB` in `ps aux`).
  - CPU spikes during requests and drops to `0%` between requests because MoE experts compute on CPU per token while GPU runs fast batched prefill (`~200–242 tok/s`) and attention micro-bursts.

### Thread Tuning (`executor`, `16K` context)
- **`-t 8` (winner):** `tg` **`23.50–23.80 tok/s`**
- **`-t 6`:** `tg` `22.33–22.79 tok/s`

---

## 2. Elected 2-Tier Model Lineup (Apache-2.0)

| Tier | Model | File in `~/models/` | Size | Layers / Experts | Native Context | Active Params | Daily Role |
|---|---|---|---|---|---|---|---|
| **`executor`** *(default)* | `Qwen/Qwen3-Coder-30B-A3B-Instruct` | `Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf` *(symlink to Ollama blob)* | `18G` (`17.28 GiB`) | 48 layers (`--n-cpu-moe 48`) | `262,144` | `3.3B` (non-thinking) | Fast nonstop `PLAN.md` execution, file creation, scoped tool calls |
| **`planner`** *(alternate)* | `Qwen/Qwen3.6-35B-A3B` | `Qwen3.6-35B-A3B-UD-Q4_K_S.gguf` | `20G` (`19.46 GiB`) | 40 layers, 256 experts, 8 active (`--n-cpu-moe 40`) | `262,144` | `3.0B` (hybrid linear/sparse attention, thinking) | Planning, architecture, hard bugs, 3-fail escalation |

### Removed / Skipped Models
- **`qwen2.5-coder:3b`:** Removed from Ollama (`ollama rm qwen2.5-coder:3b`).
- **`gpt-oss-20b`:** Download cancelled & profile removed after electing the 2-model `planner` + `executor` setup.
- **Dense 22B–32B models** (`Qwen 3.8 27B`, `Gemma 4 31B`, `Mistral Small 22–24B`, `Qwen 2.5 Coder 32B`, `DeepSeek-R1 32B`): Skipped because every token streams 14–21 GB over DDR4 (`~2–5 tok/s`).
- **2-bit compressed builds:** Skipped because 32 GB RAM fits `Q4_K_M` / `UD-Q4_K_S` comfortably without aggressive coding-quality loss.

---

## 3. Context Window & VRAM Stretch Tests (`-np 1`)

### `executor` (`Qwen3-Coder-30B-A3B-Instruct`, `Q4_K_M`)
| Context | Slots | Measured `pp` | Measured `tg` | Peak VRAM (Free) | Notes |
|---|---|---|---|---|---|
| `16,384` | auto (`4`) | *(not benchmarked on long prompt)* | `23.50–23.80 tok/s` | `2010 MiB` (`1782 MiB` free) | Initial safe baseline |
| `32,768` | `1` | *(not benchmarked on long prompt)* | `23.13 tok/s` | `2838 MiB` (`954 MiB` free) | Full speed, high headroom |
| **`40,960`** *(daily)* | **`1`** | *(not benchmarked on long prompt)* | **`23.84 tok/s`** | **`3258 MiB` (`534 MiB` free)** | **Best speed + context balance** |
| `49,152` *(max tested)* | `1` | `135.7–233.6 tok/s` (`392–1,405` tok, `f_keep=0.935–1.0`) | `18.55 tok/s` | `3692 MiB` (`100 MiB` free) | Loaded & ran 6 tasks, but VRAM pressure slowed `tg` |

### `planner` (`Qwen3.6-35B-A3B`, `UD-Q4_K_S`)
| Context | Slots | Measured `pp` | Measured `tg` | Peak VRAM (Free) | Notes |
|---|---|---|---|---|---|
| `65,536` | `1` | *(not benchmarked on long prompt)* | `23.36 tok/s` | `3284 MiB` (`508 MiB` free) | Initial live check (`OK` via OpenCode) |
| **`81,920`** *(daily)* | **`1`** | **`242.5 tok/s`** (`4,179` tok, `f_keep=0.861`) | **`21.60–23.89 tok/s`** | **`3478 MiB` (`314 MiB` free)** | **Daily config with `--reasoning-budget 1536 --no-reasoning-preserve`** |
| `98,304` *(max tested)* | `1` | `150.0–241.8 tok/s` (`862–4,096` tok, `f_keep=0.834–0.965`) | `22.04–23.90 tok/s` | `3670 MiB` (`122 MiB` free) | Passed live OpenCode smoke check (`22.92s`) |

### Key Optimization Discovery on `planner`
- With unbounded reasoning (`--reasoning-budget -1`), `planner` spun for **5,956 thinking tokens** on a single hard turn and hit the 300s request timeout.
- Adding **`--reasoning-budget 1536 --no-reasoning-preserve`** eliminated runaway thinking loops and prevented stale `<think>` traces from bloating subsequent turns' context windows.

---

## 4. Real Codebase Benchmark (`ourCloset` + `finXpense`, 6 Assigned Tasks)

Six verified bug-injection tasks were extracted in disposable clones via `scripts/build_tasks.py` (with `runs/dep_cache/<repo>/node_modules` symlinked and excluded via `.git/info/exclude`), each using a fast scoped `vitest` Verify command. Both models ran through `scripts/run_eval.py --backend openai --context context --runs 1` (using `kit/agents/step-executor.md` + per-repo `AGENTS.md`/`CLAUDE.md`).

### Summary Comparison (`runs/local_bench/sonnet_48k.json` vs `runs/local_bench/opus_80k.json`)

| Metric | `planner` (`80K`, budget `1536`) | `executor` (`48K`) | Delta (`planner` vs `executor`) |
|---|---|---|---|
| **Pass Rate** | **`83.33%` (`5 / 6`)** | **`33.33%` (`2 / 6`)** | **`+50.0` pts** |
| **Mean Time / Task** | `148.055s` | `71.88s` | `2.06×` slower |
| **Scope Violations** | `0` | `0` | `0` |
| **False Pass Claims** | `0` | `0` | `0` |
| **Invalid Tool Calls** | `2` (on 1 task) | **`0`** | `+2` |

### Per-Task Results

| Task ID | Repo · File | Verify Command | `planner` (`80K`) | `executor` (`48K`) |
|---|---|---|---|---|
| `train-ourCloset-0001` | `ourCloset` · `src/data/sync/hlc.ts` | `npx vitest run tests/unit/sync/hlc.test.ts` | **PASS** (`137.1s`, `0` invalid tc) | **PASS** (`84.1s`, `0` invalid tc) |
| `train-ourCloset-0002` | `ourCloset` · `src/data/sync/outbox.ts` | `npx vitest run tests/unit/sync/outbox.test.ts` | **PASS** (`109.7s`, `0` invalid tc) | **FAIL** `verify_failed` (`71.1s`, `0` invalid tc) |
| `train-ourCloset-0003` | `ourCloset` · `src/engine/color/oklch.ts` | `npx vitest run tests/unit/engine/oklch.test.ts` | **PASS** (`69.4s`, `0` invalid tc) | **FAIL** `verify_failed` (`36.1s`, `0` invalid tc) |
| `train-finXpense-0001` | `finXpense` · `src/core/math.ts` | `npx vitest run src/core/math.test.ts` | **FAIL** `invalid_tool_call` (`388.2s`, `2` invalid tc) | **FAIL** `verify_failed` (`43.1s`, `0` invalid tc) |
| `train-finXpense-0002` | `finXpense` · `src/services/coachFallback.ts` | `npx vitest run src/services/coachFallback.test.ts` | **PASS** (`123.1s`, `0` invalid tc) | **FAIL** `verify_failed` (`107.7s`, `0` invalid tc) |
| `train-finXpense-0003` | `finXpense` · `src/utils/validation.ts` | `npx vitest run src/utils/validation.test.ts` | **PASS** (`60.8s`, `0` invalid tc) | **PASS** (`89.1s`, `0` invalid tc) |

*(Passing `bug_injection` tasks report `files_changed: []` in `git status --porcelain` because the models cleanly restored the mutated file back to `HEAD`.)*

### 4.1 Real-Commit 10-Task Benchmark (`eval/tasks_10.jsonl`, `executor` at `40K` Daily Ctx)
Ten isolated real-commit tasks (`5` `finXpense` + `5` `ourCloset`, `source_type: "real_commit_isolated"`, `revert_to_parent` with scoped `vitest` Verify) were evaluated on `executor` (`qwen3-coder-30b`) at its daily `40,960` context:

| Run | Passed | `verify_failed` | `scope_violation` | `false_pass_claim` | `invalid_tool_calls` | Mean Time / Task |
|---|---|---|---|---|---|---|
| `runs/local_bench/executor_40k_10tasks.json` | `0.0%` (`0 / 10`) | `2` | `0` | `8` | `0` | `125.919s` |
| `runs/local_bench/executor_40k_10tasks_v2.json` *(after `run_eval.py` diff-leak fix)* | **`20.0%` (`2 / 10`)** | `6` | `2` | **`0`** | **`0`** | `105.447s` |

- **Passing tasks in `v2`:** `commit-ourCloset-0007` (`238.929s`) and `commit-ourCloset-0008` (`112.396s`).
- **Pending:** `planner` (`80K`) has not yet been benchmarked on `eval/tasks_10.jsonl`, nor has the combined **3-try `executor` -> `planner`** escalation workflow been scored end-to-end.

### Engineering Takeaway
- **`executor` is disciplined and fast** (`0` scope violations, `0` false pass claims, `0` invalid tool calls, `2.06×` faster per task) — on this 6-task sample its failures were all `verify_failed`, making it a candidate for prompt/loop tuning first and fine-tuning only if a larger held-out benchmark confirms it.
- **`planner` is far stronger on logic** (`+50.0` pts) and should handle planning, architecture, hard bugs, and 3-fail escalations.
- **Recommended daily workflow:** Run `/autopilot` with `addy` (`executor`); after 3 failed Verify attempts, switch to `addy planner` to diagnose/fix.

---

## 5. CLI, GUI, Dynamic Ports & Custom Commands

### Launchers
| Command | Behavior |
|---|---|
| `addy` | Auto-starts `executor` (`40K`) if not running, syncs OpenCode, opens OpenCode TUI in current dir with `session_context/` 25%/50%/75% checkpoints and **85%** auto-rollover (`--no-context-watch` to disable) |
| `addy planner` | Stops `executor` if running (freeing VRAM), starts `planner` (`80K`), opens OpenCode TUI with `session_context/` auto-rollover |
| `addy executor` | Explicitly starts/reuses `executor` (`40K`) and opens OpenCode TUI with `session_context/` auto-rollover |
| `addy loop [dir]` | Runs `addy-loop`: nonstop `/autopilot` (or `--prompt "..."`) with 25%/50%/75% `session_context/` checkpoints and **85%** automatic fresh-session rollover (`--tier planner\|executor`) |
| `addy-gui` | Opens the `llama.cpp` chat web UI for the active tier (`addy-gui planner`, `addy-gui executor`) |
| `addy-gui --opencode` | Opens the OpenCode Web GUI (`http://127.0.0.1:49374`) |
| `addy-gui --no-open` | Prints the active GUI URL without opening a browser |
| `addy status` / `addy stop` | Shows active tier, alias, context, port, PID, health, or stops the managed server |

### Runtime & Config Details
- **Launcher scripts:** `~/start-coder-30b.sh`, `~/.local/bin/addy`, `~/.local/bin/addy-gui`
- **OpenCode config:** `~/.config/opencode/opencode.json` (registers `llama-cpp/qwen3-coder-30b` as `Executor` at `40960` ctx and `llama-cpp/qwen3.6-35b-a3b` as `Planner` at `81920` ctx; currently defaults to `llama-cpp/qwen3-coder-30b` on `http://127.0.0.1:8081/v1`, matching `config/active.json`)
- **Dynamic port migration:** `~/start-coder-30b.sh` binds the first free port starting from `8080` (`8080..8179` + ephemeral fallback), tracks state in `/tmp/coder-30b-server.json`, reuses an already-healthy same-tier instance (preventing duplicate 4 GB VRAM OOMs), and updates `opencode.json` only *after* `/health` returns `200`.
- **On-demand internet:** Enabled in `addy` and `addy-gui --opencode` via OpenCode's built-in `WebFetch` (verified live fetching `https://example.com` in `13s`) and `websearch`. Raw `llama.cpp` chat UI (`addy-gui`) stays offline because it has no tool runner.
- **`CLAUDE.md`:** Left untouched (`@AGENTS.md`).

### Custom Dev-Kit Commands (`kit/`, synced via `node kit/sync.mjs`)
Installed in `.claude/`, `.agents/`, `.opencode/` (55 files up to date) and globally in `~/.config/opencode/` (via `node kit/sync.mjs --global-opencode`):
- **`/autopilot`** — nonstop `PLAN.md` executor (`rg`-first narrow reads, batched calls, zero filler, 3-fail escalation to `HANDOFF.md`)
- **`/next-step`** — sequential/single-step `PLAN.md` runner with 3-fail escalation
- **`/btw <question>`** — read-only 1–5 line side answer without editing files or derailing the current step
- **`/clear`** — writes compact verified `HANDOFF.md` before `/new` (OpenCode) or `/clear` (Claude Code)
- **`/session-context`** — maintains `session_context/` (`latest.md`, `executor.md`, `session-NNN.md`) at 25% milestones and rollover
- **`/setup-local-llm`** — runs hardware/repo/session audit (`scripts/doctor.py`) and cross-platform setup (`scripts/bootstrap.py`)
- **`/plan-task`**, **`/verify-plan`**, **`/progress`**, **`/session-handoff`**

---

## 6. `PLAN.md` Tuning Pipeline Status & Bugs Fixed

| Step | Component | Status | Notes |
|---|---|---|---|
| 1 | `scripts/guard.py`, `tests/test_guard.py` | **done** | Enforces `config/sources.local.json`, symlink resolution, Windows/POSIX path safety |
| 2 | `scripts/scrub.py`, `scripts/validate_rows.py`, `tests/test_rows.py` | **done** | Detects credentials/PII, enforces Section 3 schema, profile `hf_id`, and all 7 reject rules |
| 3 | `scripts/build_eval.py` | **blocked** *(script verified)* | Needs `held_out` repo (`LaunchKar` not present under `/home/armaan/Adnan/Projects`) + `eval/REVIEW.md` approval |
| 4 | `scripts/run_eval.py` | **ready** *(verified live)* | Supports Ollama & OpenAI/`llama-server` (`--backend openai`), `max_tokens: 4096`, graceful timeouts |
| 5 | `scripts/build_tasks.py` | **ready** *(verified live)* | Scoped per-file `vitest` matching, deduplication, 35% repo cap, disposable clones |
| 6 | `scripts/export.sh`, `Modelfile` | **ready** *(syntax checked)* | Preserves `TEMPLATE`, `RENDERER`, `PARSER`, `PARAMETER`, `SYSTEM` from `ollama show --modelfile` |
| 7 | `scripts/rollout.py` | **ready** *(verified live)* | Local `--allow-local` rollout produced valid `recover_check` row on `ourCloset` (`hlc.ts`) |
| 8 | `scripts/train.py` | **blocked** *(dry-run verified)* | `(repo, module)` 10% val split, p90 filtering, `-100` per-turn masking, router freeze; blocked by 4 GB VRAM & `gpu_budget: 0` |
| 9 | Export, evaluate, decide | **todo** | Awaits Steps 3, 7, 8 |

### Verified Local Checks
- `python3 -m unittest discover -s tests -v` -> **Ran 31 tests, OK** (`test_guard`, `test_rows`, `test_pipeline`, `test_session_context`)
- `node --test kit/sync.test.mjs` -> **4/4 passed**
- `node kit/sync.mjs --check` -> **Up to date: 55 files**
- `bash -n scripts/export.sh ~/start-coder-30b.sh /home/armaan/.local/bin/addy /home/armaan/.local/bin/addy-gui` -> **exit 0**
- Local `Step 5 -> Step 7 -> validate_rows.py -> Step 8 --dry-run` on `train-ourCloset-0001`:
  - `runs/local_bench/rollout_sample.jsonl`: **1 valid `recover_check` row** (`turn 02` failed `vitest` masked, recovery edits + passing `vitest` trained)
  - `train.py --dry-run --mock-tokenizer`: **`total_tokens=2557, train_tokens=460, masked_tokens=2097`**
- Training safety gate: `python3 scripts/train.py --data runs/local_bench/rollout_sample.jsonl` -> **exit `2`** (`BLOCKED: gpu_budget is 0 in config/sources.local.json; ask user before paid training.`)

### Key Bugs Caught & Fixed Along the Way
1. **Phone scrubbing regex (`scripts/scrub.py`):** Extended `_PHONE_RE` to match international hyphenated numbers (e.g., `+91 98765-43210`) without altering ISO dates (`2026-12-23`).
2. **Stale `.pyc` cache bug (`scripts/common.py`):** Rapid `git checkout` across same-size Python files within 1 second reused stale bytecode; fixed with `PYTHONDONTWRITEBYTECODE=1`.
3. **Untracked `node_modules` symlink (`scripts/common.py`):** Added `package.json` guard and `.git/info/exclude` entry inside disposable clones so cached `node_modules` never triggers false scope violations.
4. **Python 3.14 `TimeoutExpired` bytes bug (`scripts/common.py`):** Safely decoded `bytes` stdout/stderr on subprocess timeout and added `CI=true` + `npm_config_yes=false` so `npx` never hangs on interactive prompts.
5. **Unbounded `planner` thinking loops (`~/start-coder-30b.sh`):** Added `--reasoning-budget 1536 --no-reasoning-preserve` after observing a 5,956-token reasoning timeout.
6. **Ollama export metadata (`scripts/export.sh`):** Added `RENDERER` and `PARSER` alongside `TEMPLATE`/`PARAMETER`/`SYSTEM` when copying from `ollama show --modelfile`.
7. **Orphan clone `mutated_files` git diff leak (`scripts/run_eval.py`, `scripts/rollout.py`):** Closed the git diff leak on isolated commit tasks (eliminating false pass claims in `executor_40k_10tasks_v2.json`: `8` -> `0`).

---

## 7. Remaining Blockers to Start Real LoRA Training

1. **Eval & task repos:** Mount or designate a `held_out` repo in `config/sources.local.json` (`LaunchKar` and `BharatQuant` are not present in `/home/armaan/Adnan/Projects`), install `go` if including `gitQL`'s 63 Go tests, generate `eval/tasks.jsonl` (`60` tasks) + `data/tasks.jsonl` (`400+` tasks), and approve `eval/REVIEW.md`.
2. **GPU hardware & stack:** Both `profiles/qwen3-coder-30b.json` and `profiles/qwen3.6-35b-a3b.json` require **`80–96 GB VRAM`** for `bf16` MoE LoRA with PyTorch/PEFT/TRL; the local RTX 2050 only has `4 GB`.
3. **Spend approval:** `gpu_budget` in `config/sources.local.json` is currently `0`. Approve a rented GPU budget before running paid `rollout.py` (`>= 300` rows, review 30 random rows in `data/REPORT.md`) and `train.py`.
