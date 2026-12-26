# `localLlm-tuning` — Local LLM Agent & Tuning Kit

Give this folder to Claude Code on any supported machine. It detects the hardware, suggests a local coding model and a plan, and after one approval it downloads, configures and tests everything unattended.

## Quick start on a new machine

1. Open the folder in Claude Code and accept its trust prompt. A session-start hook notices that the machine is not set up, and Claude offers to do it. You can also ask for `/setup-local-llm`.
2. Read the plan: your hardware, the recommended model, download sizes, tests, whether training is possible, and anything only you can do (`sudo` commands).
3. Say yes. The run continues in the background, blocks sleep, and resumes after a stop or reboot with `python3 scripts/autosetup.py run`.
4. Afterwards, `local-llm code` opens OpenCode with your model. `local-llm start|stop|status` controls the server.

Without an agent, run the same steps yourself:

```bash
python3 scripts/autosetup.py propose            # detect and print the plan; changes nothing else
python3 scripts/autosetup.py run --approve <id> # carry out exactly that plan
python3 scripts/autosetup.py status             # progress and ETA
```

**What it recommends** (first match wins; pinned in `config/models.json`):

| Hardware | Model |
|---|---|
| NVIDIA/AMD GPU with 24 GB, or 4 GB+ VRAM with 32 GB RAM, or a 32 GB Apple Silicon Mac | Qwen3.6-35B-A3B |
| 8 GB+ VRAM, or a 16 GB Apple Silicon Mac | Qwen3.5-9B |
| 4 GB VRAM, an 8 GB Apple Silicon Mac, or no GPU with 12 GB+ RAM | Qwen3.5-4B |
| 2 GB VRAM, or no GPU with 6 GB+ RAM | Qwen3.5-2B |

Only the 35B on 4 GB VRAM and 32 GB RAM has been benchmarked in full. The others are chosen by size, and the tests measure them on your machine.

**Supported:** Linux and WSL2 (x64, arm64), and Apple Silicon Macs. On Windows, install WSL2 first; the plan says how.

**Training** runs only on your own NVIDIA GPU, if it has enough VRAM, you listed your own repos with tests, and the model scores below 90%. A tuned model replaces the original only if it scores at least 10 points higher. Renting a GPU always needs a separate yes.

## Switch models and see usage

- **Switch in the same session:** type `/models` in OpenCode and pick another model. The gateway unloads the old one, loads the new one and carries on with the same conversation. Only one local model is loaded at a time, so a switch takes as long as loading does. Cloud models you added to OpenCode are in the same list.
- **Smaller context:** a long conversation may not fit a model with a smaller context. OpenCode then has to compact it first.
- **Dashboard:** `local-llm dashboard` opens http://127.0.0.1:8070/. It shows tokens per day and per model, cached input, speed, failures, session history and recent requests, and can switch the loaded model.
- **Privacy:** the page is reachable only from this machine. The log, `runs/gateway/usage.jsonl`, holds token counts and timings, never your text.

## Share this project

`python3 scripts/share.py` writes a clean copy to `dist/`. Results, transcripts, session notes and your repo list stay out, and it refuses to finish if a private path or repo name is left. Do not zip this folder directly.

## File structure

```
AGENTS.md                    shared rules (OpenCode and Antigravity read this)
CLAUDE.md                    imports AGENTS.md for Claude Code
PLAN.md                      generic tuning plan
HANDOFF.md                   created by the first handoff
config/
  models.json                models, pinned downloads and measured results
  machine.local.json         this machine's hardware, plan and approval (git-ignored)
  active.json                name of the active profile
  sources.example.json       format for the folder allowlist
  sources.local.json         my real folders (git-ignored)
profiles/
  <model>.json               one file per model
docs/WORKSTYLE.md            measured habits and wanted behaviour
kit/                         SOURCE for commands and subagents: edit here
  skills/<name>/SKILL.md
  agents/<name>.md
  sync.mjs                   generates and installs the copies below
  sync.test.mjs
.claude/ .agents/ .opencode/ GENERATED: do not edit
scripts/ tests/ eval/        created by PLAN.md steps
data/ runs/                  created by PLAN.md steps (git-ignored)
```

## Commands (same names in Claude Code, OpenCode and Antigravity)

| Command | Does |
|---|---|
| `/plan-task <task>` | Writes PLAN.md: small steps, exact files, a check for each. No code |
| `/setup-local-llm` | Detects hardware, proposes a model and plan, then sets up, tests and trains unattended after one approval |
| `/autopilot` | Nonstop `PLAN.md` execution optimized for local model speed with 3-fail escalation |
| `/next-step` | Runs open steps in order until something fails (3 attempts), needs a decision or costs money |
| `/btw <question>` | Answers a quick side-question read-only without interrupting the active step |
| `/clear` | Saves compact verified `HANDOFF.md` before clearing chat (`/new` in OpenCode, `/clear` in Claude Code) |
| `/verify-plan` | Reviews the diff against PLAN.md and reruns the checks |
| `/progress` | One line: percent, current step, blocker |
| `/session-handoff` | Writes HANDOFF.md so a new session can continue |

Usual order: `/plan-task`, `/autopilot` (or `/next-step`), `/verify-plan`, `/session-handoff`.

## Subagents

| Subagent | Role | Can edit |
|---|---|---|
| `repo-scout` | Finds files, conventions and test commands before planning | no |
| `step-executor` | Executes exactly one step | yes |
| `plan-reviewer` | Checks the diff against the plan | no |
| `data-auditor` | Checks training rows. Stays in this workspace | no |

Claude Code and OpenCode block the edit tools for the "no" agents. Claude's `plan-reviewer` and `data-auditor` keep Bash to run checks, so for them this is not a full sandbox. In Antigravity the limit is an instruction only.

## Use it in another project

```
node kit/sync.mjs --to D:/path/to/project
node kit/sync.mjs --global-opencode
```

This copies the commands, skills and general subagents. It writes nothing if any target file already exists and was not generated by this kit. It never touches the project's CLAUDE.md or AGENTS.md. Run it again to update.

## Tune another model

1. Copy a file in `profiles/` and change its values. Read the model card and licence first.
2. Set the new name in `config/active.json`.
3. Set every step in PLAN.md back to `todo`, then run `/next-step`.
