---
name: setup-local-llm
description: Set up this project on a new machine. Detects the hardware, recommends a local model and a plan, and after one approval downloads, configures, tests and (where possible) trains unattended. Use on the first session on a machine, or when the user asks to set up, install, resume or check the local LLM.
---
`scripts/autosetup.py` does the work. You explain the plan, get one approval, and watch the run.

1. **Propose.** Run `python3 scripts/autosetup.py propose`. It only detects the hardware and saves a plan.
   - Show the user the plan it prints: machine, model, downloads, tests, training and "For you to do".
   - If a model has not been benchmarked by this project, say so. Do not promise its accuracy or speed.
   - For another model or option, run `propose` again with `--model`, `--train always|never` `--no-ollama`, `--second PROFILE` or `--no-second`. Each change gives a new plan id.
2. **Get approval.** Ask once whether to carry out that plan, then wait for a clear yes. The approval covers that plan id and nothing else.
   - The user runs any `sudo` command from "For you to do" themselves. Never run sudo.
3. **Run.** `python3 scripts/autosetup.py run --approve <id>`. It continues in the background if the session closes, and blocks sleep.
   - Do not ask again for steps in the plan.
4. **Watch.** `python3 scripts/autosetup.py status` shows the stage, progress, ETA and notes. Give an ETA only if status shows one.
   - If it stopped, read the reason and the log it names. Fix what is inside this project, then resume with `python3 scripts/autosetup.py run`.
   - Pass on anything that needs sudo, money, a missing repo or a changed plan. Never work around a failed checksum or a missing sandbox.
5. **Report.** Give the measured results from `status` and `eval/results/RESULTS_LOG.md`, including what was skipped and why.
   - Daily use: `local-llm code` opens OpenCode with the model; `/models` switches model in the same session. `local-llm dashboard` shows token use and session history.

**Limits:** a rented GPU, any upload, and any repo not listed in `config/sources.local.json` each need their own separate yes.
