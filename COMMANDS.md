# Custom Commands & Scripts Reference (`localLlm-tuning`)

## 1. Terminal CLI & GUI Launchers (`~/.local/bin/`)

These launchers exist only on the original laptop. Other machines get `local-llm` (section 3).

| Command                                            | What it does                                                                                                                                                                                                                             |
| -------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `addy` | Starts the 35B (`planner`, `80K` ctx) if not running, syncs OpenCode, opens the OpenCode TUI with `session_context/` checkpoints and 85% auto-rollover (`--no-context-watch` to disable) |
| `addy dory` | Stops the 35B and starts Dory2.0 4B 6-bit on the GPU for quick algorithm/ML questions |
| `addy planner` | Same as `addy`; switches back from Dory (`executor` is an old alias) |
| `addy loop [dir]`                                | Runs `addy-loop`: nonstop `/autopilot` (or `--prompt "..."`) with **25% / 50% / 75%** `session_context/` checkpoints and **85%** automatic fresh-session rollover (`--tier planner\|dory`)                      |
| `addy status`                                    | Shows active tier, model alias, context size, URL/port, PID, health, and OpenCode default model                                                                                                                                          |
| `addy dashboard` | Opens the usage dashboard: tokens, speed, sessions, and a model switch |
| `/models` (inside OpenCode) | Switches between the 35B, Dory and cloud models in the same session |
| `addy stop`                                      | Stops the managed `llama-server` and frees GPU VRAM                                                                                                                                                                                    |
| `addy-gui`                                       | Ensures the server is running and opens the `llama.cpp` chat Web UI (`--no-open` prints URL only)                                                                                                                                    |
| `addy-gui planner`                               | Switches to `planner` and opens the `llama.cpp` chat Web UI                                                                                                                                                                          |
| `addy-gui --opencode`                            | Opens the OpenCode Web GUI (`opencode service`)                                                                                                                                                                                        |
| `~/start-coder-30b.sh [planner\|dory] [port]` | Directly starts `llama-server` on the first free port (`8080..8179`), waits for `/health`, and syncs `~/.config/opencode/opencode.json`                                                                                          |

---

## 2. AI Agent Slash Commands (`kit/skills/` -> `.claude/`, `.agents/`, `.opencode/`, `~/.config/opencode/commands/`)

| Slash Command         | Purpose                                                                                                                                                |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `/autopilot`        | Nonstop `PLAN.md` execution: `rg`-first narrow reads, batched calls, strict `Files:` scope, 3-fail escalation, updates `HANDOFF.md` every step |
| `/next-step`        | Runs the next open `todo` step in `PLAN.md` (with 3-attempt retry cap), verifying before marking `done`                                          |
| `/btw <question>`   | Read-only quick side answer (`1–5` lines, `path:line` facts) without editing files or derailing the active step                                   |
| `/clear`            | Saves compact verified `HANDOFF.md` before resetting context (`/new` in OpenCode, `/clear` in Claude Code)                                       |
| `/plan-task <task>` | Scouts the repo and writes a testable `PLAN.md` without writing application code                                                                     |
| `/verify-plan`      | Audits completed work and git diff against `PLAN.md`, reruns `Verify`, and checks for gaps                                                         |
| `/progress`         | One-line status: `<done>/<total> steps (<percent>%). Current: <step>. Blocker: <reason>.`                                                            |
| `/session-context`  | Maintains `session_context/` (`latest.md`, `planner.md`, `executor.md`, `session-NNN.md`) at 25% milestones and rollover                     |
| `/session-handoff`  | Writes `session_context/latest.md` and `HANDOFF.md` so a new session can resume cleanly                                                            |
| `/setup-local-llm` | Detects hardware, proposes a model and plan, then sets up, tests and trains unattended after one approval (`scripts/autosetup.py`) |

---

## 3. Project Pipeline & Kit Scripts (`scripts/`, `kit/`)

| Command                                                                                                                             | Purpose                                                                                                                      |
| ----------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `python3 scripts/doctor.py`                                                                                                       | Audits OS, CPU, RAM, GPU VRAM, tools, repos, and workstyle; recommends models and flags blockers                             |
| `python3 scripts/autosetup.py propose` | Detects the hardware and prints a setup plan with its id (changes nothing else) |
| `python3 scripts/autosetup.py run --approve <id>` | Carries out that plan unattended; `run` alone resumes it |
| `python3 scripts/autosetup.py status` | Stage, progress, ETA and notes |
| `local-llm start\|stop\|status\|code\|dashboard` | Controls the models autosetup configured (`scripts/serve.py`) |
| `python3 scripts/gateway.py ensure\|stop\|status\|dashboard` | The local gateway: switches models mid-session and logs token usage |
| `python3 scripts/share.py` | Writes a copy that is safe to give to others |
| `node kit/sync.mjs`                                                                                                               | Generates `.claude/`, `.agents/`, and `.opencode/` commands, skills, and subagents from `kit/`                       |
| `node kit/sync.mjs --to <dir>`                                                                                                    | Installs dev-kit commands, skills, and general subagents into another project                                                |
| `node kit/sync.mjs --global-opencode`                                                                                             | Installs commands, skills, and general subagents globally into `~/.config/opencode/`                                       |
| `node kit/sync.mjs --check`                                                                                                       | Exits `1` if generated files are out of date                                                                               |
| `python3 scripts/build_eval.py [--check]`                                                                                         | Extracts/validates held-out + isolated-module eval tasks (`eval/tasks.jsonl`, `eval/REVIEW.md`)                          |
| `python3 scripts/run_eval.py --backend openai --endpoint http://127.0.0.1:8080 --model <alias> --tasks <jsonl> --context context` | Runs OpenCode-tool harness eval in leak-free orphan clones; supports `--smoke` and `--compare A B`                       |
| `python3 scripts/build_tasks.py [--check]`                                                                                        | Generates deduplicated training tasks in `guard.py`-verified disposable clones                                             |
| `python3 scripts/rollout.py [--allow-local]`                                                                                      | Collects and scrubs/validates model rollout trajectories (`data/train.jsonl`, `data/REPORT.md`)                          |
| `python3 scripts/validate_rows.py <jsonl>`                                                                                        | Enforces Section 3 schema, generator allowlist, secret/PII scrub, and all 7 reject rules                                     |
| `python3 scripts/train.py [--dry-run]`                                                                                            | Trains `bf16` LoRA with `(repo, module)` val split, p90 length filter, router freeze, and `-100` per-turn loss masking |
| `bash scripts/export.sh [--roundtrip \| --adapter <dir>]`                                                                          | Converts HF weights to quantized GGUF and imports into Ollama                                                                |
