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

## Restricted fold evaluation

Run the config-defined development folds D1, D2 and D3 (fold F remains sealed):

```powershell
python -m mjepa.cli research real-pilot --config configs/real_research.json --folds D1,D2,D3
python -m mjepa.cli research walkforward --config configs/real_research.json --folds D1,D2,D3
python -m mjepa.cli research report --config configs/real_research.json --stage development
```

`research real-pilot` builds 5-minute option-derived features from first-order
Greeks, Greek bid/ask and OI, fits B0/B1/ridge baselines on chronological
train/calibration sessions only, and evaluates on the config evaluation window:

| Fold | Train / cal / eval sessions | Eval days | Eval rows | Status |
| --- | --- | --- | --- | --- |
| D1 | 146 / 20 / 64 | 64 | 11,712 | EVALUATED |
| D2 | 211 / 21 / 60 | 60 | 10,980 | EVALUATED |
| D3 | 272 / 21 / 62 | 62 | 11,346 | EVALUATED |

All folds meet the configured `min_eval_sessions=60` gate. Outcome:

- Overall `status = DEV_GATE_MET_PENDING_REVIEW`; `scientific_pass = false`
  pending independent review and ADR-002 resolution; `g0/g1/g2_claimed = false`.
- H1 (quotes/IV increment over price-only ridge): relative pinball improvement
  **+20.87%** (D1), **+19.91%** (D2), **+20.20%** (D3); all 95% CI lower bounds
  positive (D1 p=0.0001, D2 p=0.0001, D3 p=0.0559; Holm-adjusted D3 p=0.279).
- H2 (Greek increment over no-Greek ridge): **+1.59%** (D1), **+0.36%** (D2),
  **-4.24%** (D3); not supported.
- B1 persistence remains better than all ridge B2 variants in raw pinball loss
  (D1 0.238 vs 0.270, D2 0.221 vs 0.282, D3 0.231 vs 0.346); B2 full interval
  coverage is 0.758 / 0.793 / 0.671.

Reports and hashes (ignored `artifacts/`):

- `artifacts/real_research/D1_evaluation.json`, `D2_evaluation.json`,
  `D3_evaluation.json`
- `artifacts/real_research/pilot_report.json` hash
  `ec76de61a421d5b78482c632ea781613bffc1609b3e4b2ac0c0b92aff82b6c2b`
- `artifacts/research/walkforward_real.json` hash
  `0f123d4acc811fc4df8e82af7bf2b8fb673945ad477871650061f73173d756ec`
- `artifacts/research/development_report.json`

## Remaining limitations

The study uses option-Greek `underlying_price` observations (not verified OHLCV
bars), has no provider publication/availability timestamps, uses first-order
Greeks only on a near-ATM 4-strike chain, and treats OI as matched on available
contracts only. It does not resolve ADR-002 canonical gaps, does not unlock
sealed holdout F, and is not a G0/G1/G2 scientific pass. Do not infer stock
OHLCV from Greek `underlying_price`.
