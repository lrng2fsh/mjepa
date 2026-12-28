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

## Outcome recorded after the frozen run (2026-12-28)

The code and protocol were committed as `c148ed76c3a0bc6a084fa9880b154738ca08a4aa`
before collection. The collector completed 384/384 requests in 1,422.43 seconds
with zero failures. Its manifest covers all 64 planned E5 sessions, all 384
required Greek/OI files, and zero hash mismatches; manifest SHA-256 is
`3314e20a189502cf8da78c9ceb4b3c5f4d14dd76e73cc2d19ec703801419015b`.
No sealed-F dates appear in the manifest. The configured embargo leaves 63
evaluation sessions (2026-07-02..2026-09-30) and 11,529 scored rows.

| E5 model | Mean pinball loss (lower is better) | Central-80% coverage |
| --- | ---: | ---: |
| B0 unconditional | 0.28881 | 0.75488 |
| B1 persistence | 0.24560 | 0.81369 |
| B1 EWMA | 0.25050 | 0.78081 |
| B2 ridge price-only | 0.25808 | 0.63735 |
| B2 ridge price/quote/IV | 0.20858 | 0.74204 |
| B2 ridge full, including Greeks | 0.20555 | 0.74863 |
| B2 GBR price-only | 0.23501 | 0.81742 |
| B2 GBR price/quote/IV | 0.23467 | 0.79729 |
| B2 GBR full, including Greeks | 0.23609 | 0.80267 |

The frozen E5 ridge comparison reduced loss by **19.18%** relative to ridge
price-only (paired-block 95% relative CI **+14.35% to +24.32%**, one-sided
`p=0.0001`). The no-Greek ridge model's 80% interval covered **74.20%**,
below the frozen 75% lower limit. **The E5 primary criterion fails.** All
three ridge variants are uncalibrated; the two B1 models and all three GBR
variants are calibrated. The exploratory GBR option increment is **+0.15%**
(95% relative CI **-1.78% to +1.84%**, unadjusted `p=0.410`, exploratory
Holm-adjusted `p=1.0`), so it provides no option-feature evidence. The Greek
increment is unsupported in both model families. B2 ridge/GBR full have lower
raw pinball loss than B1 persistence/EWMA in E5, but ridge full is uncalibrated.

`artifacts/real_research/E5_evaluation.json` is ignored raw research output:
canonical report hash `ccf34544b1ff1e00100cae5c9c079a08e7b9851dea7db8e7f6b04f32060924cd`,
file SHA-256 `94e350d30aaec0446fa62694631c17d2ad9d533fea87bc88ba35c006c0c84362`.
The report hash was recomputed and matched. The E5 walk-forward and development
aggregate reports both say `DEV_GATE_NOT_MET`; their configured two-fold
aggregate count is not an E5 success criterion. Prior aggregate reports were
copied to ignored `artifacts/_archive_before_E5_20261228/` before this run.

The restricted v2 candidate is **not validated**. Do not tune v2 on E5 or
promote it to G0/G1/G2. Any further model changes require a new question and
fresh untouched evaluation window; ADR-002 point-in-time and OHLCV gaps remain.
