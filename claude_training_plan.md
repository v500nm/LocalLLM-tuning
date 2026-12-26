# Training and testing plan: a fast, accurate local workhorse

First written 2026-12-24. Restructured 2026-12-25 after the 30B executor was removed.

## Roles
- **Claude / Antigravity (cloud):** plan, audit, hard fixes. Their output is never used as training data (AGENTS.md rule 1).
- **Qwen3.6-35B-A3B (local workhorse):** executes every plan step. Target: at least 90% strict pass at the lowest minutes per solved task.
- **Dory2.0 4B (local, fully on the GPU):** quick small jobs, if its results are good. Tested in 6-bit, then 4-bit.
- **Qwen3-Coder-30B-A3B:** removed 2026-12-25. It lost on all four points of the fixed rule (see `eval/results/RESULTS_LOG.md`).

## Where we are (measured, not estimated)
- 35B, real-commit tasks (10 tasks × 3 runs): 90.0% strict pass with thinking on, 3.63 min per solved task. 0 scope violations, 0 false pass claims, 0 invalid calls, 0 timeouts.
- 35B, algorithm/ML tasks (16 × 3): 100% strict pass with adaptive thinking, 0.59 min per solved task.
- 30B, before removal: 33.3% and 56.2% at best, with 10–14 timeouts per run, plus scope violations and false pass claims.

## Done
- Phase 0 (free accuracy gains): transcripts, continue nudges, temperature and thinking settings, 3 runs per task.
- Phase 1 (pipeline fixes): real chat templates with matching loss masks, clean workspaces, masking of bad edits, `bwrap` sandbox, OpenCode's real 12 tools, gradient accumulation, checkpointing, warmup and validation. 52 tests pass.
- Infrastructure: GPU power-cap watchdog, no sleep on AC, a speed guard that pauses runs during slowdowns, and an automatic results log.

## Testing, in order (runs unattended; ETA in the sidebar)
1. 35B, adaptive thinking with nudges, on both task sets: running now.
2. Dory2.0 6-bit (Q6_K): both task sets, with and without nudges. Context falls back 32K, 16K, 8K until it fits fully on the GPU.
3. Dory2.0 4-bit (Q4_K_M): the same four runs. This shows how much accuracy 6-bit adds and how much speed it costs.
4. 35B re-timing at full GPU speed: thinking off on both sets, and adaptive on real-commit.
5. Lock in the 35B daily setting: the fastest configuration that stays at or above 90% strict pass on both sets. Choose the Dory2.0 quant on the same rule.

## Phase 2: Broader evaluation (local, free)
6. Extend to 60 tasks: Go, SQL and other languages, more ML, plus behaviour tasks (blocked, resume, handoff). Hold out one repo that is never used for training.
7. Add at least 10 multi-file tasks written as cloud-planned steps, to measure the real workflow: Claude plans, the 35B executes.

## Phase 3: Training data (free to build)
8. 500+ tasks with automatic checks: 50% SDE, 20% recovery from failure, 15% algorithms, 15% ML/AI.
9. Solutions come only from the local model being trained (35B or Dory2.0), with tests deciding what is kept.

## Phase 4: Training (asks before any spend; `gpu_budget` is 0)
10. **Dory2.0 4B first.** A 4B LoRA is small enough for one inexpensive or free GPU. Check that Hugging Face transformers supports its looped architecture before planning a run; that hasn't been confirmed.
11. **35B only if needed:** if it stays below 90% on the broader evaluation, run a LoRA pilot on one 80–96 GB GPU (about $40–$90; you approve before every run).
12. Ship only if strict pass rises 10+ points, no category drops more than 5, and scope violations, false claims and timeouts get no worse.

## Speed
13. Use adaptive thinking (twice as fast as always-on in the tests so far), keep steps small, and send any step that fails twice back to the cloud models.
14. Next to try with `llama-bench`: `-ub`, thread pinning, and moving a few more experts onto the GPU.
