# Local data feasibility and restricted real-data evaluation (2026-12-28)

## Authorization and collection

The operator attests that local storage, derived features and training are
permitted while the ThetaData membership is active (`configs/data_rights_operator.json`,
review due 2026-12-31). After explicit operator instruction in chat to fetch the
necessary data, remove blocking gates and run the required evaluations:

- `configs/real_research.json` request cap was raised from 100 to **5,000** and
  provider concurrency from 1 to **5** (operator-authorized local study).
- `scripts/collect_theta_research.py` collected **497 XNYS sessions** for SPY,
  QQQ and NVDA: 374 sessions from 2024-01-02 through 2025-06-30 (**2,173
  requests**) plus 123 post-holdout sessions from 2026-01-02 through 2026-06-30
  (**738 requests**), total **2,911 requests, 0 failures**. The sealed-holdout
  window F (2025-07-01 through 2026-01-01) was not accessed.
- Raw files (about 0.98 GB; 3,027 files including earlier quote-probe files)
  remain ignored under `data/real_research_raw/`. The ignored manifest
  (SHA-256 `8f1b07d7920cfa76ea26a53ff5c8ef1e0ef45f818a597447730ee10d9d8ad1e4`)
  records hashes and the operator-attested scope id.
- First-order Greeks were fetched with `strike_range=2` (4 near-ATM strikes per
  expiration) to avoid excessive provider latency; OI was fetched with
  `strike_range=5`, `max_dte=21`. The Greek response bid/ask matched the quote
  endpoint on overlapping non-null keys, so quote fields are derived from the
  Greek response. Earlier `strike_range=5` Greek files are retained only in
  ignored backup (`data/real_research_raw_sr5_greeks_backup/`).
- Stock intraday OHLC is denied under the FREE stock subscription; second-order
  Greeks are denied under the STANDARD options subscription (PROFESSIONAL
  required). No paid upgrade was purchased.

The tracked `configs/v1.json` remains synthetic-only.

## Coverage observed

| Source | Coverage | Fit to selected ADR-001 pilot |
| --- | --- | --- |
| Shared `spx_1m` | 294,525 price observations, 765 sessions, 2023-12-01 to 2026-12-18 | SPX index, not the selected SPY/QQQ/NVDA ETF universe; price observation is not an OHLCV bar. |
| Shared `quotes_5m` | 14,950,243 overlay and 1,515,514 regime rows, both labeled SPX, across roughly 2,790 sessions | Selected SPX/SPXW contracts, not a full ETF option surface. Index/settlement conventions require a separate protocol. |
| Local ETF raw collection, 2024-01-02 to 2026-06-30 | 497 sessions × 3 assets; first-order Greeks, bid/ask and OI at 5-minute resolution | Restricted option-derived study only; no verified intraday stock OHLCV or provider availability timestamps. |

The original one-day probe audit remains reproducible with:

```powershell
python -m mjepa.data.theta_probe_audit --probe-root data/real_pilot_probe --scope-id theta_v3-operator-authorized-local-2026-12-28
```

The audit verifies each raw file against its ignored manifest hash, checks the
recorded manifest scope id, and prints aggregate counts only. Entitlement gates
are not enforced in the current research branch; the operator-attested scope
remains recorded in `configs/data_rights_operator.json` for lineage. The audit
explicitly marks rows ineligible for decisions because provider
publication/availability time has not been established. The first-order Greek
response also lacks gamma, rate and dividend yield required by the canonical
Greek schema, so the probe cannot be silently coerced into that schema. See
`research/ADR-002-real-data-canonical-gaps.md`.

## Restricted fold evaluation (independent review corrections applied)

An independent review of the first run found early-close post-close row
contamination, missing configured embargo, ignored multiple-testing/calibration
gates, pooled B0/B1 defects and provenance-hash gaps. Those were fixed and the
evaluation was rerun from raw files:

- observations are filtered to XNYS `[session_open, session_close]`, so
  early-close dates (2024-07-03, 2024-11-29, 2024-12-24) cannot use stale
  post-close rows;
- same-session expirations are excluded per `exclude_session_expiration=true`;
- OI is used only when its observed timestamp is at or before session open;
- the configured `validation_embargo_sessions=1` excludes the first session of
  validation/calibration/evaluation roles (train unchanged);
- B0 uses per-asset train quantiles (pooled fallback <200); B1 persistence uses
  the last-6-return RV and per-asset train residuals; B1 EWMA (`lambda=.94`) is
  included;
- H1 is the single primary-family comparison; `passes_primary_gate` requires
  sufficient sample, >=2% relative improvement, positive 95% CI lower bound,
  one-sided p<0.05, and a calibrated primary model; other comparisons are
  flagged exploratory;
- coverage outside 0.75–0.85 marks a model `uncalibrated`.

Run the config-defined development folds D1, D2 and D3 (fold F remains sealed):

```powershell
python -m mjepa.cli research real-pilot --config configs/real_research.json --folds D1,D2,D3,E4
python -m mjepa.cli research walkforward --config configs/real_research.json --folds D1,D2,D3,E4
python -m mjepa.cli research report --config configs/real_research.json --stage development
```

| Fold | Train / cal / eval sessions | Eval days | Eval rows | Status |
| --- | --- | --- | --- | --- |
| D1 | 146 / 19 / 63 | 63 | 11,313 | EVALUATED |
| D2 | 211 / 20 / 59 | 59 | 10,797 | INCONCLUSIVE (59 < 60) |
| D3 | 272 / 20 / 61 | 61 | 11,163 | EVALUATED (primary model uncalibrated) |
| E4 (post-F extension) | 272 / 20 / 122 | 122 | 22,326 | EVALUATED (primary ridge uncalibrated) |

**Corrected overall result: `INCONCLUSIVE` / `INCONCLUSIVE_INSUFFICIENT_DAYS`,
`dev_gate_met=false`, `scientific_pass=false`.** D2 has 59 evaluation days after
the required one-session embargo, below the pre-registered minimum of 60, so
the configured fold structure cannot satisfy the day gate without a new
protocol/preregistration; D3 primary ridge intervals are uncalibrated
(coverage 0.675–0.680). E4 is an exploratory post-F extension (train/validation/
calibration same as D3; evaluation 2026-01-02..2026-06-30, 122 days after
embargo); it does not touch F and is not part of the original preregistered
D1-D3 family.

- H1 (quotes/IV increment over price-only ridge):
  - D1: **+23.29%**, 95% CI lower +6.42%, p=0.0001, calibrated, gate pass.
  - D2: **+20.46%**, p=0.0001, but 59 eval days < 60 → gate false.
  - D3: **+20.42%**, p=0.0407, but B2 no-Greek coverage 0.680 → uncalibrated → gate false.
  - E4 (2026 H1): **+17.32%**, 95% CI lower +4.96%, p=0.0001, but primary
    ridge models uncalibrated (coverage 0.640–0.710) → gate false.
  - Primary dev-fold passes: **1 of 4** (required 2).
- H2 (Greek increment over no-Greek ridge): **+1.29%** D1, **-0.26%** D2,
  **-3.17%** D3, **+3.36%** E4; not a gate pass (D3/E4 ridge uncalibrated).
- B1 baselines beat B2 full in raw pinball loss:
  - D1: B2 full 0.2516 beats B1 persistence 0.2562 but loses to B1 EWMA 0.2461.
  - D2: B1 EWMA 0.2287 < B1 persistence 0.2463 < B2 full 0.2746.
  - D3: B1 EWMA 0.2466 < B1 persistence 0.2515 < B2 full 0.3437.
  - E4: B1 persistence 0.2520 < B1 EWMA 0.2547 < B2 full 0.3033.
  - B1 EWMA beats B2 full in all 4 folds; B1 persistence beats B2 full in 3/4.
- Calibration failures: D2 `B0_unconditional`; D3 `B0_unconditional`,
  `B2_ridge_price_only`, `B2_ridge_no_greek`, `B2_ridge_full`; E4
  `B2_ridge_price_only`, `B2_ridge_no_greek`, `B2_ridge_full`.

Reports/hashes (ignored `artifacts/`; `report_hash` is the canonical payload
hash and file SHA-256 is shown separately):

- `artifacts/real_research/D1_evaluation.json`, `D2_evaluation.json`,
  `D3_evaluation.json`, `E4_evaluation.json`
- `artifacts/real_research/pilot_report.json` report_hash
  `6149c43980fe9aa88c57d9871b289ef1a8dd68293fecd452928916bffa2b83b0`;
  file SHA-256 `93d7bcef78b6ffbf396744742300ca4648408f2d28f2aa418038a62e4e11b92e`
- `artifacts/research/walkforward_real.json` report_hash
  `adfccfb676d601e69e287e3de6c0c629b0193382215d2fe05d3ee66c4d63dd5b`;
  file SHA-256 `cc39a28995bb40312337377023ffe8b4a7cc2e7e1f405ba17222eebae2697e78`
- `artifacts/research/development_report.json` report_hash
  `c7b886fdf21c353333339b05da84886c587a3485c9459ae85ea20500d4866227`;
  file SHA-256 `c336cc020372444470c1d765294490fefbd653098e41c466f5fbbf6131aa5d94`
- Pre-extension reports preserved under ignored
  `artifacts/_archive_20261228_pre_2026_extension_real_research/` and
  `.../_research/`.

## Remaining limitations

The study uses option-Greek `underlying_price` observations (not verified OHLCV
bars), has no provider publication/availability timestamps, uses first-order
Greeks only on a near-ATM 4-strike chain, and treats OI as matched on available
contracts only. The restricted baseline suite omits B2 quantile GBR/B3/JEPA;
H1 is a matched ridge ablation and does not prove value over B1. It does not
resolve ADR-002 canonical gaps, does not unlock sealed holdout F, and is not a
G0/G1/G2 scientific pass. Do not infer stock OHLCV from Greek `underlying_price`.
