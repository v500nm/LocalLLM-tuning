---
name: session-context
description: Maintain the session_context/ folder for both planner and executor models, updating markdown files every 25% context usage and before session rollover.
---
Maintain `session_context/` in the project root so `planner` and `executor` never lose context across milestones or automatic rollovers.

## Folder layout
- `session_context/latest.md`: active context & handoff auto-served to any new session
- `session_context/planner.md`: planner model notes (goal, architecture/decisions, open questions, next step)
- `session_context/executor.md`: executor model notes (active step, files in scope, checks/verify results, next action)
- `session_context/session-NNN.md`: per-session 25% / 50% / 75% / rollover log

## Rules for both Planner and Executor
1. **On session start:** Read `session_context/latest.md` and your role file (`session_context/planner.md` or `session_context/executor.md`) if present.
2. **At every 25% context usage (25%, 50%, 75%):** Update your role file (`session_context/planner.md` or `session_context/executor.md`) above `## Auto-Checkpoint` (or run `python3 scripts/session_context.py checkpoint --tier <planner|executor> --pct <25|50|75>`) with verified facts only: goal/step, decisions, edited files, exact check outputs, and next action.
3. **On full-context rollover:** `addy` / `addy-loop` automatically saves `session_context/latest.md` and auto-serves it to the fresh session. Never store secrets or credentials in `session_context/*.md`.
