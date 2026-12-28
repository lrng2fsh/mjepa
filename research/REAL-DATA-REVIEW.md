# Independent review and correction record — restricted real-data study (2026-12-28)

Independent reviewer: separate review session (read-only), reviewing commit
`9dc4886` plus `research/LOCAL-DATA-FEASIBILITY.md`, ADR-001/002 and artifacts.
Gate opinion: **do not approve a scientific gate**; `scientific_pass=false` was
correct, but the first `DEV_GATE_MET_PENDING_REVIEW` claim was not defensible.

## Findings and resolutions

| Severity | Finding | Resolution |
| --- | --- | --- |
| BLOCKER | Early-close sessions included provider-filled post-close rows (e.g. 2024-07-03, 2024-11-29, 2024-12-24) in features/targets. | `build_real_pilot_rows` filters observations to XNYS `[session_open, session_close]` via `session_bounds_open_close`; regression test covers 2024-07-03 (25 rows, latest decision 12:30 ET). |
| MAJOR | Configured `validation_embargo_sessions=1` was not applied; all range sessions entered val/cal/eval. | `_sessions_for_fold` now reads/uses configured embargo; artifacts record `embargo_sessions`/`embargo_policy`/`split_sha256`. D2 eval becomes 59 days (<60) and overall result becomes INCONCLUSIVE. |
| MAJOR | Holm correction was computed but ignored by the H1 gate; D3 was counted positive despite non-significance. | H1 is the single primary-family comparison; `passes_primary_gate` requires sufficient sample, >=2% improvement, positive 95% CI lower bound, one-sided p<0.05 and a calibrated model; other comparisons are flagged exploratory with separate Holm correction. |
| MAJOR | B0 pooled across assets, B1 used pooled residuals and `rv12/2` rather than configured persistence definition; B1 dominance was not surfaced; B1 EWMA/B2 GBR missing. | B0/B1 now use per-asset train quantiles (pooled fallback <200), B1 uses last-6-return RV, B1 EWMA (`lambda=.94`) added, B1 dominance and restricted baseline-suite omissions are recorded in artifacts/docs. B2 GBR/B3/JEPA remain out of the restricted baseline suite and are explicitly documented. |
| MAJOR | Calibration threshold 0.75–0.85 was not enforced/flagged; D3 ridge coverage 0.675–0.680. | Each model gets `calibration_status`; uncalibrated models are listed per fold/report; `passes_primary_gate` requires calibrated model; coverage is noted as row-pooled, not dependence-aware. |
| MAJOR | Provenance checks missing: cross-config walkforward/report mixing, hash covered only descriptor subset, clock/revision/split missing. | Fold report loader verifies `config_sha256` and recomputes `report_hash`; report builder verifies walk-forward config/hash; full-report hashes include status/fields; reports include code revision, UTC clock, environment, split hash, rights scope and manifest hash. |
| MINOR | Same-session expiry included despite `exclude_session_expiration=true`. | DTE filter honors config (`dte >= 1` when excluded); regression test covers it. |
| MINOR | OI availability timestamp ignored. | OI rows are filtered to observed timestamp <= session open; empty pre-open OI fails closed. |
| MINOR | Validation role unused / tests lacked scientific invariants. | Validation coverage is required and `validation_used_for_tuning=false`; tests cover F rejection, missing coverage, embargo, early-close, expiry exclusion, tamper fails closed. |

## 2026 extension

After the corrected D1-D3 run, the operator asked to add more days and test
again. Because F (2025-07-01..2026-01-01) is sealed, 123 post-F 2026 H1
sessions (2026-01-02..2026-06-30; 738 requests, 0 failures) were added and an
exploratory fold E4 was configured (train/validation/calibration same as D3,
evaluation 2026 H1, 122 days after embargo). E4: H1 +17.32% (p=0.0001) and H2
+3.36%, but B2 price-only/no-Greek/full coverage 0.640/0.688/0.710 marks them
uncalibrated, so E4 gate is false; B1 persistence/EWMA beat B2 full. Overall
remains INCONCLUSIVE (D2 59 days; primary gate pass count 1 of 4 required 2).
F was not accessed.

## v2 feature/model iteration (2026-12-28)

Added log-volatility persistence features, IV term-structure slope/skew/IQR,
per-asset ridge with per-asset calibration residual quantiles, and per-asset
HistGB quantile GBR with calibration-split conformal adjustment. Results:
B2 ridge/GBR beat B1 persistence/EWMA in all folds; GBR coverage 0.761–0.815
(calibrated all folds); ridge H1 increments +2.25%/+8.12%/+14.71%/+9.09%
(only D2/D3/E4 p<0.05, D3/E4 uncalibrated, D2 59 days); GBR H1 increments
+0.21%/+3.12%/-1.02%/-0.89%; H2 unsupported. Primary H1 gate passes 0/4;
overall remains INCONCLUSIVE. The earlier ~20% H1 signal was largely due to a
weaker price-only linear baseline; with log-vol features and nonlinear GBR it
mostly disappears. Previous reports remain archived under ignored
`artifacts/_archive_20261228_pre_2026_extension_*` for the pre-2026 extension.

## Serious JEPA vs B3 test (E6)

Separate pre-registered E6 test (2026-10-01..2026-12-28; 61 sessions/60 eval
days; protocol hash `9d5e0f84…`, code revision `bd70839`): **NOT_SUPPORTED**.
JEPA finetuned 0.29309 vs matched B3 0.23227 (-26.19%, p=0.9989); JEPA
collapsed all seeds (effective rank 1.262–1.300); calibrated coverage but
worse than E6 tabular baselines (ridge full 0.20933, GBR full 0.22774, B1
0.24785). Report hash `314b68ef…`, file SHA `7f9c01d5…`. Full record:
`research/JEPA-SERIOUS-TEST-RESULT.md`. E5 remains the separate frozen
tabular study (`research/PROSPECTIVE-V2-E5.md`).

## Corrected outcome (rerun on local raw data)

- Status: `INCONCLUSIVE` / `INCONCLUSIVE_INSUFFICIENT_DAYS`; `dev_gate_met=false`;
  `scientific_pass=false`; no F access.
- Eval days after embargo: D1 63, D2 59 (<60), D3 61.
- H1 relative improvement: D1 +23.29% (p=0.0001, calibrated, gate pass), D2
  +20.46% (p=0.0001, insufficient days), D3 +20.42% (p=0.0407, uncalibrated).
- H2 relative improvement: +1.29% D1, -0.26% D2, -3.17% D3 — unsupported.
- B1 EWMA beats B2 full in all 3 folds; B1 persistence beats B2 full in D2/D3.
- D3 ridge models `B2_ridge_price_only/no_greek/full` uncalibrated (coverage
  0.674/0.680/0.675); D2 `B0_unconditional` uncalibrated.
- Canonical ADR-002 gaps remain (availability timestamps, stock intraday OHLCV,
  second-order Greeks); this study is restricted option-derived only.

## Prospective restricted v2 check: E5 (2026-12-28)

The v2 feature/model iteration followed inspection of D1-D3/E4. Its new
prospective restricted test was frozen and committed before E5 collection in
`research/PROSPECTIVE-V2-E5.md` (`c148ed7`). The 64-session July–September 2026
window was collected locally with 384/384 successful requests and zero file
hash mismatches. After the embargo, E5 has 63 evaluation days and 11,529 rows.

Ridge no-Greek improves over ridge price-only by 19.18% (`p=0.0001`), but its
central-80% coverage is 0.742, below the frozen 0.75 minimum; the E5 primary
criterion therefore fails. Calibrated GBR yields only +0.15% for the same
option-feature comparison (`p=0.410`, exploratory Holm-adjusted `p=1.0`).
Greek increments remain unsupported. No F data was collected or scored.
The restricted v2 candidate remains unvalidated; retain the losing and
inconclusive results and do not tune on E5.
