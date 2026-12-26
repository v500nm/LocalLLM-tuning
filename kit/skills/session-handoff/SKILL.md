---
name: session-handoff
description: Write HANDOFF.md so a new session can continue without this conversation. Use when the user wants to save context, update the md for the next session, or stop for now.
---
Check the real state first: PLAN.md statuses, `git status`, the recent diff and the latest check results. Then update `session_context/latest.md` (and `session_context/planner.md` or `session_context/executor.md`) and replace HANDOFF.md in the project root with:

- **Done:** steps completed, each with the command that proved it
- **Not verified:** anything changed but not tested
- **Pending:** open steps in order
- **Blocked:** the reason and what would unblock it
- **Decisions:** choices made in this session that are not written elsewhere
- **Next command:** the exact first thing to run

If the project already has its own handoff process, follow that instead. Include verified facts only. Never include secrets or credentials. Keep it under one page.
