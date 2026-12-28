# MJEPA implementation agent contract

## Authority
Read README, MASTER-PLAN, the active milestone, referenced normative docs, configs/v1.json and contracts. Do only the authorized milestone. Scientific goals and acceptance metrics cannot be changed to make a run pass. If a conflict or missing provider/driver detail blocks progress, create an ADR proposal and mark BLOCKED; never invent a response schema or fabricate observations.

## Non-negotiable
- No paid actions, cloud uploads, live provider calls, commercial data collection, Jev calls or orders unless the operator explicitly authorizes the specific activity and the rights manifest allows it. Synthetic data only by default. No brokerage execution implementation in this release.
- Raw quotes, fitted features, weights, embeddings and other potentially restricted artifacts never go into Git, public logs, external AI prompts or unapproved compute. Secrets via env vars; .env, artifacts, data, logs and checkpoints ignored. License lineage propagates into every artifact. No synthetic fixture may contain licensed market records.
- Strict point-in-time joins: event_ts <= decision_ts AND available_ts <= decision_ts. Store offsets/time zones, exchange calendars, contract IDs, adjustment/deliverable status, and masks. Do not use future fills, final OI, revised macro or retrospectively selected universes as features. No global normalization, quantizer fitting, calibration, neighbor index or pretraining across test dates.
- Bound costs: read configs; sprint cap is operator-authorized, not permission to spend. Enforce disk/request/time limits. Never auto-purchase an upgrade.
- Fail closed on missing coverage, stale snapshots, unsupported instruments, NaN predictions, unauthorized credentials, invalid schema, unknown rights or high uncertainty. No automatic fallback that fabricates values.
- Keep deterministic CPU fixtures, typed interfaces, pure numerical functions and immutable run provenance. Reproducibility includes seeds, config hash, split hash, code revision, environment lock, data hashes and clock. No hidden network access during unit tests.
- Do not use general-purpose language model confidence as calibrated market probability. No model may bypass hard portfolio risk, compliance or no-trade decisions.
- Do not silently rework existing components, change target/horizon definitions, alter gates, modify frozen tests, delete evidence or use test results for tuning. Preserve failure logs and negative research.

## Milestone lifecycle
1. Confirm prerequisites and gate status from implementation/milestones.json and an operator-approved status ledger (initially all planned).
2. State scope, check existing code, create feat/mXX-short-name and isolate files. Do not push or merge unless authorized.
3. Implement in the specified order, write unit and integration tests first where possible, update documentation. No unrelated UI, agents, orchestration or speculative features.
4. Run exact commands plus `pytest -q`, `ruff check .`, `mypy src/mjepa` once M00 establishes them. Report actual stdout summary, hashes/paths, skipped tests and reason, observed runtime and memory. Missing tool/test is a failure to verify, not PASS.
5. Fill templates/HANDOFF.md and relevant run/gate templates. The reviewer checks diff, tests, scientific invariants and sample artifact output. Require explicit gate approval (including scientific results) before successor tasks. Status values: PLANNED, IN_PROGRESS, ENGINEERING_PASS, SCIENTIFIC_PASS, NEGATIVE_RESULT, BLOCKED, DEFERRED. Engineering success alone cannot satisfy a scientific gate.
6. Commit only intended files; preserve prior accepted behavior. Stop; no auto-merge, no expansion.

## Review escalations
Mandatory independent review: provider rights, timestamp alignment, Greeks/units, splits and sample embargo, target encoder/EMA stop-gradient, loss collapse, forecast calibration, execution accounting, uncertainty and multiple testing, external providers and promotion policy. Cheap implementers follow explicit contracts; an independent reviewer may be a capable model or human but must verify with actual tests and artifacts. If gate is negative, snapshot all evidence and seek approval for a new preregistered hypothesis. Never retune on sealed holdout.
