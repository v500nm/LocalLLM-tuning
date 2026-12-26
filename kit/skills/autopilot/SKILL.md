---
name: autopilot
description: Smartest, fastest nonstop execution of PLAN.md until complete, blocked after 3 failures, or gated on approval/cost.
---
Execute open `PLAN.md` steps nonstop with minimal token overhead and strict verification.

1. **Load once:** Read `AGENTS.md` (or `CLAUDE.md`), `session_context/latest.md` (if present), `session_context/executor.md` (if present), `HANDOFF.md` (if present), and `PLAN.md`. Do not re-read unchanged files.
2. **Select step:** Pick the first step with Status `todo`.
   - If an earlier step is `blocked` and this step depends on it, stop and report the blocker.
   - If the step says `(ask first)`, costs money, deploys, migrates a real DB, or deletes data, stop and ask first.
3. **Speed discipline (especially for local models):**
   - Search with `rg`/`grep` before reading; read only target line ranges (<120 lines).
   - Batch independent tool calls; skip filler prose between tool calls.
   - Edit **only** files listed in the step (`Files:`). Never touch tests unless the step explicitly lists them.
4. **Execute & verify:**
   - Delegate to `step-executor` if available and tool-capable; otherwise execute directly under the same rules.
   - Run `Verify` verbatim once. Never skip, weaken, or mock away failing checks.
   - **3-fail escalation:** If `Verify` fails, diagnose root cause from the output and retry a distinct fix within `Files:` up to **3 attempts**. On the 3rd failure, set `Status: blocked` with the exact error, write `HANDOFF.md`, and stop immediately to escalate back to `planner` / Claude / the user.
5. **Checkpoint at every step & 25% context milestones:**
   - When `Verify` passes, set `Status: done` in `PLAN.md` (and its status summary table), update `HANDOFF.md`, and update `session_context/executor.md` + `session_context/latest.md` (compact verified facts: done steps, current step, key findings) so a fresh session can resume at any time without losing context.
   - Immediately loop back to step 2 without waiting for confirmation.
6. **Finish cleanly:** When all safe steps are `done` (or stopped on a gate/blocker), write `HANDOFF.md` with verified facts only and report: steps passed, exact Verify outputs, and any blocker/next action.
