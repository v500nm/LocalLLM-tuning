---
name: plan-task
description: Write a PLAN.md of small, testable steps for a development task, without writing code. Use when the user asks for a plan before building.
---
Plan the task given with this command. If none was given, use the user's latest request.

1. Read the project's CLAUDE.md or AGENTS.md, `session_context/latest.md` and `session_context/planner.md` if present, and HANDOFF.md if present.
2. Use the `repo-scout` subagent, if available, to find the real files, conventions and test commands. Otherwise look them up yourself.
3. If PLAN.md exists and has open steps, do not overwrite it. Ask whether to extend or replace it.
4. Write PLAN.md in the project root, using `PLAN.template.md` from this skill's folder.

Rules for steps:
- One concern each, about 1 to 3 files, with exact paths.
- Verify is one command that runs unattended. If no test exists, an earlier step adds it.
- Name the exact change. Avoid "improve", "clean up", "as needed" and "etc."
- Never guess an API, flag or requirement. Check it, or list it under Open questions.
- Mark steps that cost money, deploy, migrate a real database or delete data with `(ask first)` in the title.

Do not write application code. Update `session_context/planner.md` (and `session_context/latest.md`) with the plan goal, key decisions, and open questions (keeping updates at 25% context milestones). Finish with the step count, the open questions, and whether the plan is ready to run.
