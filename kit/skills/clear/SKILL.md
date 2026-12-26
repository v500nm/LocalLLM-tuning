---
name: clear
description: Checkpoint verified state to HANDOFF.md for a clean context reset so nonstop PLAN.md execution stays fast.
---
Prepare a zero-loss context reset before clearing the chat (`/new` in OpenCode, `/clear` in Claude Code).

1. Check `PLAN.md` statuses and `git status -s` (do not run slow test suites unless a step was just edited and unverified).
2. Write a compact `HANDOFF.md` (<20 lines) and update `session_context/latest.md` (plus `session_context/planner.md` or `session_context/executor.md`) with:
   - **Done:** `done` step numbers + verify command
   - **Current:** first `todo` (or `blocked`) step
   - **Next command:** `/autopilot` (or exact command to run next)
3. Reply in 3 lines: current progress (`done/total`), confirmation that `HANDOFF.md` and `session_context/latest.md` are saved, and `Run /new (OpenCode) or /clear (Claude Code), then /autopilot.`
