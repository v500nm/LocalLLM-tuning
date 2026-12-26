# Project & Hardware Summary (`localLlm-tuning`)

## 1. Hardware
- **Laptop:** HP Victus 15 (Ubuntu Linux)
- **CPU:** Intel Core i5-12450H (4 P-cores / 8 threads + 4 E-cores)
- **RAM:** 32 GB dual-channel DDR4-3200 (`~30 GiB` usable)
- **GPU:** NVIDIA GeForce RTX 2050 (`4096 MiB` total / `~3792 MiB` usable, Ampere `sm_86`, `prime-select: on-demand`)

## 2. Where We Started
- Unbuilt `PLAN.md` (`Steps 1–9` all `todo`) with only `kit/` and `profiles/`, `config/sources.local.json` pointing to Windows `D:/` paths, `gpu_budget: 0`, and no `scripts/` or `tests/`.
- `ollama` had `qwen3-coder:30b` (`18 GB`) and `qwen2.5-coder:3b` (`1.9 GB`), with no CUDA `llama.cpp` build, no `addy` CLI/GUI launchers, and no OpenCode `/autopilot`, `/btw`, or `/clear` commands.

## 3. Where We Are Now
- **Local 2-tier CUDA `llama.cpp` setup (`~/llama.cpp` built with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`, `--n-cpu-moe` expert offloading):**
  - **`executor` (default, `addy`):** `Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf` (`18G`), `40,960` daily ctx (`48K` max tested), `135.7–233.6 tok/s` `pp` (`392–1,405` tok) / `23.84 tok/s` `tg` (`40K`), `3258 MiB` VRAM (`534 MiB` free). Non-thinking, fast `PLAN.md` runner.
  - **`planner` (alternate, `addy planner`):** `Qwen3.6-35B-A3B-UD-Q4_K_S.gguf` (`20G`), `81,920` daily ctx (`96K` max tested) with `--reasoning-budget 1536 --no-reasoning-preserve`, `242.5 tok/s` `pp` (`4,179` tok, `f_keep=0.861`) / `21.60–23.89 tok/s` `tg`, `3478 MiB` peak VRAM (`314 MiB` free).
  - Removed `qwen2.5-coder:3b` and skipped dense 22B–32B / `gpt-oss-20b`.
- **CLI, GUI & Dev-Kit Workflow:**
  - `~/.local/bin/addy`, `~/.local/bin/addy-gui` (`llama.cpp` chat UI default, `--opencode` for OpenCode Web GUI), and `~/start-coder-30b.sh` with automatic port migration (`8080` -> `8081+`), post-`/health` `~/.config/opencode/opencode.json` sync, and on-demand internet (`WebFetch` / `websearch`).
  - Added `/autopilot`, `/btw`, and `/clear` in `kit/`, synced to `.claude/`, `.agents/`, `.opencode/` (`47` files) and `~/.config/opencode/` (`20` files).
- **Pipeline, Verification & Initial Benchmark:**
  - Full `Steps 1–8` scripts built and verified (`26/26` Python unit tests, `4/4` Node kit tests, `rollout.py --allow-local -> validate_rows.py -> train.py --dry-run` verified on `ourCloset`).
  - Closed the `mutated_files` git diff leak in `scripts/run_eval.py` and `scripts/rollout.py`.
  - Early 6-task benchmark (`ourCloset` + `finXpense`): `planner` (`80K`) **83.33% (`5/6`)** at `148.1s` mean (`2` invalid tool calls on 1 task) vs `executor` (`48K`) **33.33% (`2/6`)** at `71.9s` mean (`0` scope violations, `0` invalid tool calls).
  - Detailed breakdown saved in `llmreport.md`, `CHANGELOG.md`, and `HANDOFF.md`.

## 4. What We Are Targeting Next
1. **Trustworthy 30-task × 3-run benchmark** at daily settings (`executor` `40K`, `planner` `80K`) scoring the full **3-try `executor` -> `planner`** workflow, with a **stop bar of `>= 80%` pass rate, `0` scope violations, and `0` false pass claims**.
2. **Loop & prompt improvements (one change at a time):** Label failure causes (`wrong file`, `misread test output`, `wrong logic`, `bad tool call`), feed exact failing assertions into retries, update `kit/agents/step-executor.md`, and A/B test `executor` temperature and `planner` reasoning budget (`1536` vs `3072`).
3. **Speed & model sweeps:** Tune `-ub`, P-core pinning, and `--spec-type` n-gram speculative decoding via `llama-bench`, and evaluate newer alternatives (Qwen4, Nemotron Cascade-3, or North Mini Code) if needed.
4. **Fine-tuning only if local loop + better base models stall below 80%:** Real `bf16` MoE LoRA requires an `80–96 GB` cloud GPU (`gpu_budget > 0` approval) and `400+` training tasks.
