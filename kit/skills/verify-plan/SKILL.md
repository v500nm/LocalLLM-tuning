---
name: verify-plan
description: Review completed work against PLAN.md, checking scope, missing pieces and real test results. Use when the user asks whether the plan was executed properly or whether anything is left.
---
1. Use the `plan-reviewer` subagent if available. Otherwise do the review yourself without editing application code.
2. For each `done` step, compare the diff with its Files and Change fields, then rerun Verify.
3. Report anything missing, any file changed outside the plan, any weakened test and any invented API.
4. If the plan is based on a source inventory, compare against it and list the gaps.

Finish with `APPROVED`, or a list of fixes written as new PLAN.md steps. Add those steps to PLAN.md only if the user agrees. Never claim 100% while any check was skipped or failed.
