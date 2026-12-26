# How I work (measured 2026-12-23)

Sources: Claude Code history from 2026-11-06 to 2026-12-23 on this PC, and the Antigravity summary database. Counts are approximate.

| Signal | Value | What the model must learn |
|---|---|---|
| Claude Code prompts | 1,115, median 89 characters | Act on short, typo-heavy prompts, sometimes with Hinglish |
| Busiest hours | 3 PM, then midnight to 1 AM | Nothing. |
| Antigravity conversations | 205, of which 113 are nested subagent runs | Handle delegated, single-purpose tasks |
| Tool calls | about 15,100, of which about 10,900 are Bash | Shell competence matters more than chat quality |
| Most edited file types | .md 561, .ts 297, .js 215, .go 208, .sql 154, .tsx 108, .py 84 | Go and SQL deserve as much weight as Next.js. C# barely appears |
| Checks run | vitest 324, tsc 245, docker 163, eslint 160 | Verify with the repo's own commands |
| Failed tool results | 427 of about 15,100 | Recovery examples are scarce and must be generated |

My recurring instructions, turned into target behaviours:

| I say | Wanted behaviour |
|---|---|
| "proceed", "continue", "complete the pending" | Read PLAN.md or HANDOFF.md, find the first open step, start it. Do not ask what to do |
| "dont stop until its done" | Continue through passing steps. Stop only on a blocker |
| "how much done, percent only" | Answer in one line |
| "update the md so new session starts where we left" | Write a handoff containing verified facts only |
| "check if anything is left" | Compare against the source inventory, list the gaps, never claim 100% without evidence |
| "do the safe and best suited execution" | Pick the conservative option, state it in one line, go |

Project rules differ and can conflict. One of my repos bans Docker, while others use it. **Train the model to read and obey the repo's CLAUDE.md or AGENTS.md. Never train one repo's rule in as a universal habit.**
