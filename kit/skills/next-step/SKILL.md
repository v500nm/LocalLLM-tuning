---
name: next-step
description: Continue PLAN.md from its first open step and keep going while checks pass. Use when the user says proceed, continue, complete the pending work, or don't stop until done, and a PLAN.md exists.
---
1. Read `AGENTS.md` (or `CLAUDE.md`), `session_context/latest.md` (if present), `PLAN.md`, and `HANDOFF.md` (if present) once.
2. Pick the first step whose Status is `todo`. If an earlier step is `blocked`, report it and stop unless the later step clearly does not depend on it.
3. If the title says `(ask first)`, or the step would cost money, deploy, migrate a real database or delete data, ask and wait.
4. Give that one step to `step-executor` if available and able to edit/run commands; otherwise do it yourself under the same rules: locate lines first (`rg`), read narrow ranges, edit only the listed files, and run `Verify` verbatim.
5. Confirm the `Verify` output yourself before trusting a pass. On failure, retry distinct fixes within the listed files up to 3 attempts total; on the 3rd failure, set `Status: blocked`, write `HANDOFF.md`, and stop to escalate.
6. Set `Status: done` if `Done when` is true (and update any Status summary table).
7. Repeat nonstop from step 2 without pausing. If the user asked for only one step, stop after it.

Do not commit or push unless the user or the plan says so. When you stop, run the `session-handoff` skill, then report which steps passed, what stopped you and what is needed next.
