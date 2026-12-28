# Repeatable prompt for any low-cost coding agent

Run one approved milestone per session. Replace MXX and branch only. Give the agent repository access, not licensed data or vendor credentials.

```text
Implement MJEPA milestone MXX on a separate feature branch.
Read AGENTS.md, MASTER-PLAN.md, configs/v1.json,
implementation/MXX.md and every referenced normative document.
Verify the approved predecessor evidence before changing files.
Use the current repository, not an invented prior implementation.
Implement only the card scope, with conforming interfaces and tests.
Run every validation command, plus full pytest, ruff, mypy.
Use synthetic fixtures unless the operator provided the actual rights
manifest and explicit scope. No paid calls, cloud, Jev, orders, or held-out
test unlock is authorized by this prompt.
Do not replace the math, data semantics, target, split or acceptance
criteria with a simpler but different variant. If you cannot implement
one correctly, return a blocker and ADR proposal. Escalate any ambiguity
that could affect causality, numerical accuracy or scientific validity.
Record exact commands, results, costs and changed files using
templates/HANDOFF.md, and request independent review.
Do not merge, push, self-approve a scientific gate, or proceed to
the next milestone.
```

Independent review prompt:
```text
Review milestone MXX against AGENTS.md, the card and linked design docs.
Inspect actual code/diff, run tests and reproduce a representative
artifact. Look specifically for silent data leakage, numerical mistakes,
changed scientific criteria, unjustified dependencies, costs and rights.
Distinguish engineering pass, scientific pass, negative and inconclusive.
Return findings with file/line references, severity and corrective tests.
Approve only scope supported by evidence; reject incomplete verification.
Do not tune on holdout or change preregistered metrics.
```
