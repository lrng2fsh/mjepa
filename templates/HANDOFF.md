# Implementation handoff — restricted real-data evaluation (M07 in progress)

- **Milestone / branch / commit:** M07 restricted real-data evaluation / `feat/remove-entitlement-gates` / commit after this handoff (do not push/merge without authorization).
- **Prerequisites and approvals:** M00–M03 engineering operator-approved; M04–M06/M08–M14 proposals pending independent review; operator explicitly authorized local ThetaData collection, removal of blocking request/entitlement gates, and required evaluations in chat on 2026-12-28. Synthetic default `configs/v1.json` unchanged. Sealed holdout F remains locked.
- **Scope implemented:** `scripts/collect_theta_research.py` (bounded local SDK collector, 5 workers, 5,000-request cap, no cloud/export/orders); `src/mjepa/real_research.py` config-fold D1/D2/D3 restricted evaluation; `src/mjepa/research/walkforward.py` real fold report loading with config/hash verification; `src/mjepa/research/report.py` real development report and artifact validation; `tests/unit/test_real_research.py`; independent review record `research/REAL-DATA-REVIEW.md`.
- **Data collected:** 497 XNYS sessions (2024-01-02..2026-06-30; 374 dev + 123 post-F 2026 H1) × SPY/QQQ/NVDA, first-order Greeks (`strike_range=2`, bid/ask) + OI (`strike_range=5`, max_dte=21); 2,911 final-pass requests, 0 failures, ~0.98 GB ignored under `data/real_research_raw/`; manifest hash `8f1b07d7920cfa76ea26a53ff5c8ef1e0ef45f818a597447730ee10d9d8ad1e4`. Sealed F (2025-07-01..2026-01-01) untouched. Stock OHLC and second-order Greeks remain unentitled; no paid upgrade.
- **Corrections after independent review:** XNYS open/close filtering of early-close provider rows; configured `validation_embargo_sessions=1`; same-session expiry exclusion; OI timestamp <= session open; per-asset B0/B1, last-6-return RV, B1 EWMA; calibrated/primary-H1 significance gate; config/hash verification for fold/walkforward reports; code revision/clock/environment/split hash; tests for invariants.
- **Commands executed (v2 feature/model iteration):**
  - `python -m mjepa.cli research real-pilot --config configs/real_research.json` (default all non-sealed folds D1,D2,D3,E4; exit 0) → pilot report hash `55f4f41ea89423e82cf4e7f5971d8bf4e27f4139a6cd392bc95f7c83037b1f21`, status `INCONCLUSIVE`/`INCONCLUSIVE_INSUFFICIENT_DAYS`.
  - `python -m mjepa.cli research walkforward --config configs/real_research.json --folds D1,D2,D3,E4` (exit 0) → `walkforward_real.json` hash `534c4a49…`, positive folds 0/4, dev_gate_met false, scientific_pass false.
  - `python -m mjepa.cli research report --config configs/real_research.json --stage development` (exit 0) → development report hash `e3e5a642…`, synthetic_only_evidence false.
  - `pytest -q`, `ruff check .`, `mypy src/mjepa`, `python scripts/check_spec.py` — final results in commit verification.
- **Results (v2):** Added log-vol persistence, IV term slope/skew/IQR, per-asset ridge calibration and per-asset HistGB quantile GBR (conformal calibration). Eval days after embargo D1 63, D2 59 (<60), D3 61, E4 122. B2 ridge/GBR beat B1 persistence/EWMA in all folds; GBR calibrated all folds (coverage 0.761–0.815). H1 ridge +2.25%/+8.12%/+14.71%/+9.09% (p=0.12/0.009/0.027/0.0001; D3/E4 ridge uncalibrated; primary gate 0/4). GBR H1 +0.21%/+3.12%/-1.02%/-0.89% (0/4). H2 unsupported. Overall INCONCLUSIVE; D3/E4 ridge and D2/D3 B0 uncalibrated. Session counts D1 146/19/63, D2 211/20/59, D3 272/20/61, E4 272/20/122 (train/cal/eval).
- **Artifacts/hashes:** ignored `artifacts/real_research/{D1,D2,D3,E4}_evaluation.json`, `artifacts/real_research/pilot_report.json` file SHA-256 `33e2ee8e…`; `artifacts/research/walkforward_real.json` file SHA-256 `f0802d87…`; `artifacts/research/development_report.json` file SHA-256 `93c75c4a…`; pre-extension reports archived under ignored `artifacts/_archive_20261228_pre_2026_extension_*`; no raw licensed records in Git.
- **Unresolved blockers:** D2 config fold has only 59 eval days after required embargo vs min 60 (requires new protocol/preregistration, not gate weakening); D3/E4 ridge calibration failures; H2 unsupported; with strong price-only log-vol baseline and calibrated GBR the option incremental H1 signal shrinks/does not pass; ADR-002 canonical gaps (provider availability timestamps, stock intraday OHLCV, second-order Greeks); E4 is exploratory post-F extension; independent scientific approval pending.
- **Gate status proposed:** M07 remains `IN_PROGRESS` / gate `PENDING`; restricted study `INCONCLUSIVE`, `scientific_pass=false`; no F unlock, no promotion, no orders.
- **Independent reviewer decision:** independent review completed (`research/REAL-DATA-REVIEW.md`); not approved for scientific gate. Next work requires resolving D2 day count protocol, D3 calibration, baseline/JEPA suite and ADR-002 canonical data gaps before any scientific claim.

## Frozen E5 continuation (2026-12-28)

- The v2 iteration was acknowledged as post-result exploratory. Commit `c148ed7`
  fixed exploratory GBR labels and Holm use, required a clean tracked Git
  worktree for real evaluation, added tests, and froze the separate E5 config
  and protocol before collection (`research/PROSPECTIVE-V2-E5.md`).
- E5 collection: 64 sessions, 384/384 local requests, zero failures, 1,422.43
  seconds, 384/384 files present, zero manifest hash mismatches. The sealed F
  window remains absent from the raw manifest. After embargo: 63 evaluation
  days and 11,529 scored rows.
- E5 ridge no-Greek versus ridge price-only: +19.18% pinball improvement,
  95% relative CI +14.35% to +24.32%, `p=0.0001`; no-Greek coverage 0.742
  fails the frozen [0.75, 0.85] band, so the primary E5 criterion fails.
  Calibrated exploratory GBR option increment is +0.15%, `p=0.410`,
  Holm-adjusted `p=1.0`; Greek increment unsupported. Full model raw loss
  beats B1 baselines, but ridge variants remain uncalibrated.
- Verification: `pytest -q` 198 passed (174.48 s), `ruff check .` passed,
  `mypy src/mjepa` passed; E5 report hash recomputed successfully. E5 report
  code revision is the frozen `c148ed7`, config SHA-256 is
  `ba3d9f4470b44a694c041385611fa5865e6fece843a6dadd0c1da5ddde230c0d`.
  Prior aggregates were archived locally under ignored
  `artifacts/_archive_before_E5_20261228/` before the E5 walk-forward/report.
- **Decision:** restricted v2 candidate remains unvalidated. Do not tune on
  E5 or claim G0/G1/G2. ADR-002 gaps and independent review remain open.

## Pre-registered restricted JEPA vs B3 serious test (E6, 2026-12-28)

- Protocol `research/JEPA-SERIOUS-TEST-PROTOCOL.md` and config
  `configs/real_research_jepa.json` committed at `1afefb2`/`bd70839` before
  scoring E6 (fresh post-E5 2026-10-01..2026-12-28; 61 sessions, 60 eval days
  after embargo, 8,784 eval rows; 366/366 Greek/OI files present).
- Result **NOT_SUPPORTED** (`scientific_pass=false`): JEPA finetuned pinball
  loss 0.29309 vs matched supervised B3 0.23227 (relative -26.19%, 95% CI
  [-0.0967,-0.0239], p=0.9989); JEPA encoder collapsed all 3 seeds (effective
  rank 1.262-1.300 < 8). Coverage calibrated (JEPA 0.842, B3 0.755).
- E6 tabular baselines on same rows: B1 persistence 0.24785, B2 ridge full
  0.20933, B2 GBR full 0.22774. Artifacts: `artifacts/jepa_serious_test/E6_report.json`
  report hash `314b68efc722e4b5459fe0986c04b41a3a81b767332ad6163e77e142cd906796`,
  file SHA-256 `7f9c01d5daf359224e66a36cb735569ba0761b849384d55450e1b1b4005235cf`.
- Decision: this restricted small-GRU JEPA implementation is not supported.
  Do not tune on E6; any further JEPA work requires a new architecture question
  and a fresh untouched evaluation window. E5 is preserved separately; F
  untouched; no G0/G1/G2 claim.

## ADR-002 timing audit (2026-12-29)

- Added read-only `src/mjepa/data/theta_timing_audit.py` with synthetic unit
  coverage. It verifies the raw manifest hashes, audits every OI file and the
  first Greek session in each available month, and emits counts only.
- On the current 622-session local manifest, 1,866 OI files hold 515,238 rows;
  all are stamped 06:30 ET, on their session date and before market open.
  The 90 sampled Greek files hold 1,712,404 rows: all
  `underlying_timestamp` values equal the Greek timestamp, and none have an
  explicit availability column. See `research/ADR-002-real-data-canonical-gaps.md`.
- Local shared `catalog.duckdb` has no `md_bars` rows or SPY/QQQ/NVDA
  instrument entries. No ETF OHLCV or Greek publication-lag source was found.
  Canonical V1 G0 remains blocked; the timing audit cannot promote E5/E6.
- The E6 result document now records a post-run arithmetic correction: actual
  model input was 21 numeric features plus 3 asset indicators (24 dimensions),
  not the 18+3 stated in the frozen protocol. The protocol, code and scores
  are unchanged.
