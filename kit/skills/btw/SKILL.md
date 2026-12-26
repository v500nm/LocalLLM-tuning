---
name: btw
description: Answer a quick side-question without editing files, running heavy commands, or derailing the active PLAN.md step.
---
Answer the user's side question (`$ARGUMENTS` or latest prompt) in read-only mode.

1. Do NOT edit any file, run tests/builds, or change `PLAN.md` status.
2. Locate only what you need (`rg`/`grep` first, narrow line ranges).
3. Reply in 1–5 concise lines with exact `path:line` facts only, then state the current open `PLAN.md` step to resume.
