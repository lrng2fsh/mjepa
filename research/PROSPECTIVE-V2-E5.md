# Frozen restricted ETF v2 evaluation: E5

Recorded 2026-12-28 before collecting or scoring any E5 ETF records.
This is a new prospective test of the v2 feature/model iteration. It does not
retroactively turn D1/D2/D3/E4 into confirmatory evidence and cannot satisfy
canonical G0/G1/G2 while ADR-002 data gaps remain.

## Frozen sample and inputs

- Universe: SPY, QQQ, NVDA. Source: local ThetaData first-order option Greeks
  with bid/ask (`strike_range=2`) and open interest (`strike_range=5`,
  `max_dte=21`), in ignored `data/real_research_raw/` only.
- Evaluation: XNYS 2026-07-01 inclusive through 2026-10-01 exclusive, fold E5.
  Collector dry-run planned 64 sessions and 384 requests, with zero already
  present on 2026-12-28. The configured one-session leading embargo leaves
  63 planned evaluation sessions, exceeding the 60-session minimum.
- Train, validation and calibration boundaries equal D3: train
  [2024-01-01, 2025-02-01), validation [2025-02-01, 2025-03-01), calibration
  [2025-03-01, 2025-04-01). Existing roles are not refit using E4 outcomes.
- Config: `configs/real_research_e5.json`, SHA-256 of canonical loaded config
  `ba3d9f4470b44a694c041385611fa5865e6fece843a6dadd0c1da5ddde230c0d`.
  Pin the code revision with a clean tracked Git worktree before evaluation.
- Do not access the sealed F window [2025-07-01, 2026-01-01). No feature,
  hyperparameter, threshold or role change based on E5 outcomes.

## Question and decision rule

The single restricted E5 primary comparison is B2 per-asset ridge with
price, quote and IV features versus the same ridge with price features only.
Measure equal-asset daily mean pinball loss over the common E5 days. Report
relative improvement, one-sided paired moving-block bootstrap p-value, and
95% confidence interval using the frozen five-session block, 10,000 resamples
and seed 7321. The restricted E5 criterion requires at least 2% improvement,
positive CI lower bound, p<0.05, at least 60 evaluation sessions and central
80% coverage in [0.75, 0.85]. This is one new restricted test, not a retest of
the original D1-D3 gate.

Report all B0, B1 persistence/EWMA, B2 ridge and HistGB GBR losses, coverage,
Greek increment and price-only comparisons, including losing results. GBR and
Greek comparisons are exploratory; use Holm-adjusted p-values for exploratory
reference thresholds and never count them as a primary pass. If the E5 primary
comparison fails, record a negative or inconclusive result and do not tune v2
on E5. If it passes, request independent scientific review before any broader
claim; the canonical data gaps still preclude G0/G1/G2.

## Collection and scoring sequence

1. Commit this protocol, code, tests and config. Confirm the tracked worktree
   is clean and record the commit ID.
2. Collect only E5 sessions locally with `scripts/collect_theta_research.py`
   using the frozen config and date range. Inspect request failures, file
   coverage and aggregate manifest hashes without publishing raw records.
3. Run `research real-pilot --folds E5` against the frozen config, then inspect
   the ignored fold report. Keep the E5 report distinct from D1-D3/E4 outputs.
4. Record outcome and limitations verbatim, including the canonical gaps in
   `research/ADR-002-real-data-canonical-gaps.md`.
