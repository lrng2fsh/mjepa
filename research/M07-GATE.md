# Gate review — M07 (BLOCKED_G0_RIGHTS; synthetic rehearsal only)

Gate/milestone: M07 core scientific walk-forward experiment
Engineering pass? Actual commands/logs: Engineering tooling implemented; scientific execution is **BLOCKED**. `research preregister --config configs/v1.json --hypothesis H1-H3 --dry-run` exit 0 (`status=DRY_RUN_VALIDATED`, `execution_authorized=false`, `scientific_pass=false`, `real_data_blocked=true`, primary family H1,H3 sequential, source rights `BLOCKED_REAL_DATA`, preregistration hash `f478168252f3cf9fefc2ffee6fcfe4840f134535b70307f48b71aabffc9b0fc4`). `synthetic generate --config configs/v1.json --sessions 160 --seed 42 --mode signal` exit 0 (149.1 s; 160 sessions; raw counts underlying_bars 37,332 / option_quotes 1,230,750 / leakage_sentinel 36,852; synthetic raw fixture only). `research walkforward --config configs/v1.json --folds D1,D2,D3 --synthetic` exit 0 with status **BLOCKED**, `gate_status=BLOCKED_G0_RIGHTS`, `scientific_pass=false`, `real_data_blocked=true`; folds: D1 `INCONCLUSIVE` (existing 11 metric rows; 19 evaluation days < 60), D2 `NOT_MATERIALIZED` (baseline evaluation artifact missing; fold not built), D3 `NOT_MATERIALIZED`; `all_folds_materialized=false`; report hash `6f28998fca1cfb57c28649df833d47eb86266932ebd700480d9c1853b5b90339`; trial ledger appended 1 new entry. `research report --config configs/v1.json --stage development` exit 0 with status **BLOCKED**, `gate_status=BLOCKED_G0_RIGHTS`, `scientific_pass=false`, `real_data_blocked=true`, `f_accessed=false`, report hash `4a595c3c7552cee217296ee03fc316f7ade8526b00f4751fcc2cac8c4ebbb58b`. Targeted `pytest -q tests/scientific/test_holdout_guard.py tests/scientific/test_paired_cohort.py` = 7 passed; full `pytest -q` = 136 passed; ruff/mypy/spec pass.
Real data authorized? Evidence: No — `configs/data_rights.json` status `BLOCKED_REAL_DATA`; real-data paths require written rights/G0/operator approval and raise `RightsError`/`GateError`; non-dry-run preregistration and final/sealed report fail closed. No paid/cloud/provider calls.
Scientific status (not applicable / negative / inconclusive / pass): **BLOCKED** (not applicable/not passed). G0 real-data rights/quality evidence is absent; synthetic rehearsal cannot satisfy G0–G4. D1 synthetic evaluation is INCONCLUSIVE; D2/D3 are not materialized; no real market result or alpha claim.
Preregistered criteria and measured result with confidence intervals: Dry-run draft pre-registers H1/H3 sequential primary family (H1 first; H3 confirmatory only if H1 passes), H2 exploratory, target Y_6 log realized variance, quantiles [.1,.5,.9], 10,000 moving-block bootstrap (block 5, seed 7321, min 60 eval sessions), G1 >=2% dev improvement and positive pair CI, G2 JEPA >=2% plus no collapse, trial cap 12, spend cap $0. No real-data measurement or CI exists; no synthetic pass is promoted.
Coverage by asset/day and exclusions: D1 synthetic labels/baselines artifact exists with 19 evaluation days (57 asset-days) and remains INCONCLUSIVE; D2/D3 synthetic fold artifacts absent; raw 160-session generation does not imply materialized canonical/feature/label folds and was not counted as results. Sealed F excluded and never loaded.
Comparator, seeds, sample counts, trial count, costs: Prereg supersedes/records B0/B1/B2/B3/JEPA arms, seeds [42,43,44] final seed 42, core trial cap 12, approved spend $0; walkforward recorded one trial ledger attempt; no paid/compute spend beyond local CPU.
Causality, embargo, train-only fit checks: Existing D1 artifacts have split/feature/label hashes; holdout guard refuses sealed F in split loader and research walkforward/report; exact common-day cohort intersection preserves losing days; paired daily series hash recorded. No F lookup or unlock; no candidate selection.
Calibrated? Economic sensitivity? (if applicable): No real-data calibration/economic evaluation; G4 not attempted; M07 report explicitly lists required future evidence (written rights, 20-session pilot coverage, materialized folds, independent review).
Unresolved limitations: M04–M06 engineering approvals pending; M07 scientific execution blocked by G0 real data rights/quality and absence of materialized D2/D3 synthetic folds; synthetic D1 is INCONCLUSIVE with sparse surface coverage; M08+ conditional milestones deferred/not authorized; no final report or F unlock; independent reviewer decision pending.
Reviewer's disposition: BLOCKED — cannot approve scientific M07; reviewer/operator must provide rights/G0 evidence and explicit research authorization before any real-data run or F unlock.
Approved next scope: None; do not start M08+ or unlock F. Provide written data rights, approved entitlements, 20-session pilot and materialized preregistered folds for a future approved M07 execution.

## Update 2026-12-28 ? restricted real-data D1-D3 evaluation (independent review corrected)

- Operator authorized local ThetaData collection/evaluation; 374 XNYS sessions collected locally (2,173 final-pass requests, 0 failures), raw ignored.
- Independent review (`research/REAL-DATA-REVIEW.md`) found early-close contamination, missing embargo, ignored multiple-testing/calibration gates, baseline/provenance gaps; all were fixed and the evaluation rerun.
- Corrected result: **INCONCLUSIVE** / `INCONCLUSIVE_INSUFFICIENT_DAYS`; `dev_gate_met=false`; `scientific_pass=false`; no F access.
- Eval days after embargo: D1 63, D2 59 (<60), D3 61.
- H1: D1 +23.29% (p=0.0001, calibrated, gate pass); D2 +20.46% (insufficient days); D3 +20.42% (p=0.0407, B2 uncalibrated). Primary passes 1/3 (required 2).
- H2: +1.29% / -0.26% / -3.17% (unsupported). B1 EWMA beats B2 full in all folds; B1 persistence beats B2 full in D2/D3.
- Calibration failures: D2 B0; D3 B0/B2_ridge_price_only/no_greek/full. ADR-002 canonical gaps remain (availability timestamps, stock intraday OHLCV, second-order Greeks).
- Gate remains **not passed**; no scientific approval, no F unlock, no promotion.

## Update 2026-12-28 ? post-F 2026 H1 extension E4

- Added 123 post-F XNYS sessions (2026-01-02..2026-06-30; 738 requests, 0 failures), total 497 sessions / 2,911 final-pass requests; sealed F untouched.
- Exploratory config fold E4 (train/val/cal same as D3; eval 2026 H1; 122 days after embargo, 22,326 eval rows).
- E4: EVALUATED; H1 +17.32% (p=0.0001), H2 +3.36%, but B2 ridge models uncalibrated (coverage 0.640?0.710) so gate false; B1 persistence/EWMA beat B2 full.
- Overall remains INCONCLUSIVE / INCONCLUSIVE_INSUFFICIENT_DAYS; positive dev folds 1 of 4 (required 2); scientific_pass=false; F not accessed; no approval.

## Update 2026-12-28 ? v2 feature/model iteration

- Added log volatility persistence, IV term slope/skew/IQR, per-asset ridge calibration and per-asset HistGB quantile GBR with conformal calibration.
- B2 ridge/GBR now beat B1 persistence/EWMA in all 4 folds; GBR coverage 0.761?0.815 (calibrated all folds).
- H1 primary ridge: D1 +2.25% (p=0.12), D2 +8.12% (p=0.009, 59 days), D3 +14.71% (p=0.027, ridge uncalibrated), E4 +9.09% (p=0.0001, ridge uncalibrated) -> primary gate 0/4.
- GBR H1: +0.21% / +3.12% / -1.02% / -0.89% (0/4). H2 Greeks unsupported in both families.
- Overall INCONCLUSIVE / INCONCLUSIVE_INSUFFICIENT_DAYS; scientific_pass=false; F untouched; no gate approval.

## Update 2026-12-28 ? pre-registered restricted JEPA vs B3 serious test (E6)

- Frozen protocol `research/JEPA-SERIOUS-TEST-PROTOCOL.md`/config `configs/real_research_jepa.json`; fresh post-E5 E6 2026-10-01..2026-12-28 (61 sessions, 60 eval days after embargo; 366/366 files complete).
- Result **NOT_SUPPORTED** (`scientific_pass=false`): JEPA finetuned 0.29309 vs matched B3 0.23227 (-26.19%, p=0.9989); JEPA collapsed all seeds (rank 1.262?1.300 <8); calibrated coverage (JEPA .842, B3 .755).
- E6 tabular baselines: B1 .24785, B2 ridge full .20933, B2 GBR full .22774. Report hash `314b68ef?`, file SHA `7f9c01d5?`; full record `research/JEPA-SERIOUS-TEST-RESULT.md`.
- No tuning on E6; no G0/G1/G2; F untouched; E5 preserved separately.
