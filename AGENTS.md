# Model tuning workspace

Tunes an open-weight coding model to execute PLAN.md steps. `kit/` also holds commands and subagents that can be installed in any project.

## New machine
If `python3 scripts/autosetup.py status` says "Not set up", offer the setup in your first reply and follow the `setup-local-llm` skill. Detecting and proposing is free to do. Download, install and run only after the user approves the plan; then carry it out without asking again.

## Read first (skip files that are not there)
- `PLAN.md`: the work, in order
- `config/models.json`: models autosetup may recommend, with their downloads and measured results
- `config/active.json`: which model profile is active
- `profiles/<active>.json`: every model-specific value
- `config/sources.local.json`: allowed, held-out and excluded folders (private, git-ignored)
- `docs/WORKSTYLE.md`: how short prompts should be interpreted

## Rules
1. Never train on Claude or Gemini output, or on output from an unknown model.
2. Never read a source folder that is not explicitly allowed in `config/sources.local.json`.
3. Ask before anything that costs money, every time.
4. Read source repos through a disposable clone. Never modify the originals.
5. Keep model names, hardware and training settings in the profile, never hard-coded in scripts.
6. Report a check as passed only after running it. Show the real output.
7. Edit commands and subagents in `kit/`, then run `node kit/sync.mjs`. Never edit the generated copies.
8. Keep client names, private paths and secrets out of every tracked file.
