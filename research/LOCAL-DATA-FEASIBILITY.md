# Local data feasibility and restricted real-data evaluation (2026-12-28)

## Authorization and collection

The operator attests that local storage, derived features and training are
permitted while the ThetaData membership is active (`configs/data_rights_operator.json`,
review due 2026-12-31). After explicit operator instruction in chat to fetch the
necessary data, remove blocking gates and run the required evaluations:

- `configs/real_research.json` request cap was raised from 100 to **5,000** and
  provider concurrency from 1 to **5** (operator-authorized local study).
- `scripts/collect_theta_research.py` collected **374 XNYS sessions**
  (2024-01-02 through 2025-06-30) for SPY, QQQ and NVDA: **2,173 final-pass
  requests, 0 failures**. The sealed-holdout period (from 2025-07-01) was not
  accessed.
- Raw files (about 0.73 GB; 2,289 files including earlier quote-probe files)
  remain ignored under `data/real_research_raw/`. The ignored manifest records
  hashes and the operator-attested scope id.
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
| Local ETF raw collection, 2024-01-02 to 2025-06-30 | 374 sessions × 3 assets; first-order Greeks, bid/ask and OI at 5-minute resolution | Restricted option-derived study only; no verified intraday stock OHLCV or provider availability timestamps. |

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
python -m mjepa.cli research real-pilot --config configs/real_research.json --folds D1,D2,D3
python -m mjepa.cli research walkforward --config configs/real_research.json --folds D1,D2,D3
python -m mjepa.cli research report --config configs/real_research.json --stage development
```

| Fold | Train / cal / eval sessions | Eval days | Eval rows | Status |
| --- | --- | --- | --- | --- |
| D1 | 146 / 19 / 63 | 63 | 11,313 | EVALUATED |
| D2 | 211 / 20 / 59 | 59 | 10,797 | INCONCLUSIVE (59 < 60) |
| D3 | 272 / 20 / 61 | 61 | 11,163 | EVALUATED (primary model uncalibrated) |

**Corrected overall result: `INCONCLUSIVE` / `INCONCLUSIVE_INSUFFICIENT_DAYS`,
`dev_gate_met=false`, `scientific_pass=false`.** D2 has 59 evaluation days after
the required one-session embargo, below the pre-registered minimum of 60, so
the configured fold structure cannot satisfy the day gate without a new
protocol/preregistration; D3 primary ridge intervals are uncalibrated
(coverage 0.675–0.680).

- H1 (quotes/IV increment over price-only ridge):
  - D1: **+23.29%**, 95% CI lower +6.42%, p=0.0001, calibrated, gate pass.
  - D2: **+20.46%**, p=0.0001, but 59 eval days < 60 → gate false.
  - D3: **+20.42%**, p=0.0407, but B2 no-Greek coverage 0.680 → uncalibrated → gate false.
  - Primary dev-fold passes: **1 of 3** (required 2).
- H2 (Greek increment over no-Greek ridge): **+1.29%** D1, **-0.26%** D2,
  **-3.17%** D3; not supported.
- B1 baselines beat B2 full in raw pinball loss:
  - D1: B2 full 0.2516 beats B1 persistence 0.2562 but loses to B1 EWMA 0.2461.
  - D2: B1 EWMA 0.2287 < B1 persistence 0.2463 < B2 full 0.2746.
  - D3: B1 EWMA 0.2466 < B1 persistence 0.2515 < B2 full 0.3437.
- Calibration failures: D2 `B0_unconditional`; D3 `B0_unconditional`,
  `B2_ridge_price_only`, `B2_ridge_no_greek`, `B2_ridge_full`.

Reports/hashes (ignored `artifacts/`; `report_hash` is the canonical payload
hash and file SHA-256 is shown separately):

- `artifacts/real_research/D1_evaluation.json`, `D2_evaluation.json`,
  `D3_evaluation.json`
- `artifacts/real_research/pilot_report.json` report_hash
  `d91007ab9b4fdc4e69ef052b6a3723929b77d23f41819100c64ccab2ab5e170f`;
  file SHA-256 `360dcdaf340e381410e891f846e8a003b9edd1f83c77afe07d9db9bb511cd1ec`
- `artifacts/research/walkforward_real.json` report_hash
  `b295a017c459bd0017338bf4a80ee253da3bed76b5ebdee40bb1810c93daaf0e`;
  file SHA-256 `f0edc3acf4063ce3fb1339acf7936b01c23767179e60f328e38835fc69a33fdb`
- `artifacts/research/development_report.json` report_hash
  `787d9559817c067fb06244875d76089de6b4c43ac006359b008b62c5dfa08665`;
  file SHA-256 `f9c9d4a3c8ca00c0644cafa8f29583a08fe68c7163efdd4bfbf4889272dd85fe`

## Remaining limitations

The study uses option-Greek `underlying_price` observations (not verified OHLCV
bars), has no provider publication/availability timestamps, uses first-order
Greeks only on a near-ATM 4-strike chain, and treats OI as matched on available
contracts only. The restricted baseline suite omits B2 quantile GBR/B3/JEPA;
H1 is a matched ridge ablation and does not prove value over B1. It does not
resolve ADR-002 canonical gaps, does not unlock sealed holdout F, and is not a
G0/G1/G2 scientific pass. Do not infer stock OHLCV from Greek `underlying_price`.
