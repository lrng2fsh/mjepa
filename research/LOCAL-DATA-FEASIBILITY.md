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

The one-day probe audit remains reproducible with:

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

## Restricted fold evaluation (v2 after independent review)

An independent review of the first run found early-close post-close row
contamination, missing configured embargo, ignored multiple-testing/calibration
gates, pooled B0/B1 defects and provenance-hash gaps. Those were fixed
(`research/REAL-DATA-REVIEW.md`) and the evaluation was extended with a
post-result exploratory v2 feature/model iteration:

- observations are filtered to XNYS `[session_open, session_close]`;
- same-session expirations are excluded per `exclude_session_expiration=true`;
- OI is used only when its observed timestamp is at or before session open;
- configured `validation_embargo_sessions=1` excludes the first session of
  validation/calibration/evaluation roles (train unchanged);
- v2 features add log-volatility persistence (`rv6`, `log_rv6`, `log_rv12`,
  `log_ewma`), IV term-structure slope, IV skew and IV IQR; option features are
  quotes/IV (`no_greek`) and full adds Greeks;
- B0 is per-asset train quantiles (pooled fallback <200); B1 uses last-6-return
  RV, per-asset residuals, and EWMA `lambda=.94`;
- B2 ridge is **per-asset** with per-asset calibration residual quantiles;
  B2 HistGB quantile GBR is per-asset with conformal calibration on calibration
  sessions; all medians/scalers are train-only;
- H1 remains the single preregistered primary-family comparison
  (`B2_ridge_no_greek` vs `B2_ridge_price_only`); `passes_primary_gate` requires
  sufficient sample, >=2% improvement, positive 95% CI lower bound, one-sided
  p<0.05 and calibrated model; GBR and other comparisons are exploratory;
- coverage outside 0.75–0.85 marks a model `uncalibrated`.

Run the configured non-sealed folds D1, D2, D3 and post-F exploratory E4:

```powershell
python -m mjepa.cli research real-pilot --config configs/real_research.json --folds D1,D2,D3,E4
python -m mjepa.cli research walkforward --config configs/real_research.json --folds D1,D2,D3,E4
python -m mjepa.cli research report --config configs/real_research.json --stage development
```

| Fold | Train / cal / eval sessions | Eval days | Eval rows | Status |
| --- | --- | --- | --- | --- |
| D1 | 146 / 19 / 63 | 63 | 11,313 | EVALUATED |
| D2 | 211 / 20 / 59 | 59 | 10,797 | INCONCLUSIVE (59 < 60) |
| D3 | 272 / 20 / 61 | 61 | 11,163 | EVALUATED |
| E4 (post-F extension) | 272 / 20 / 122 | 122 | 22,326 | EVALUATED |

**Overall: `INCONCLUSIVE` / `INCONCLUSIVE_INSUFFICIENT_DAYS`,
`dev_gate_met=false`, `scientific_pass=false`.** D2 has 59 evaluation days after
the required one-session embargo (<60); primary dev-fold passes are 0/4
(required 2). E4 is an exploratory post-F extension (train/validation/calibration
same as D3; evaluation 2026-01-02..2026-06-30; 122 days after embargo); it does
not touch F and is not part of the original preregistered D1-D3 family.

### v2 results

- **Stronger price-only baseline changed the H1 interpretation:** adding
  log-volatility persistence features let price-only models absorb most of the
  earlier apparent option edge. B2 ridge H1 increments are D1 +2.25%
  (p=0.12), D2 +8.12% (p=0.009, 59 days), D3 +14.71% (p=0.027, ridge
  uncalibrated), E4 +9.09% (p=0.0001, ridge uncalibrated). Primary gate 0/4.
- **B2 now beats B1 baselines:** B1 persistence/EWMA never beat B2 ridge full
  or B2 GBR full in any fold. Example raw losses (lower is better):
  - D1: B2 ridge full 0.2040, B2 GBR full 0.2121, B1 EWMA 0.2461, B1 persistence 0.2562.
  - D2: B2 ridge full 0.2055, B2 GBR full 0.2092, B1 EWMA 0.2287, B1 persistence 0.2463.
  - D3: B2 ridge full 0.2284, B2 GBR full 0.2426, B1 EWMA 0.2466, B1 persistence 0.2515.
  - E4: B2 ridge full 0.2190, B2 GBR full 0.2315, B1 persistence 0.2520, B1 EWMA 0.2547.
- **Calibrated GBR does not show option increments:** GBR H1 increments are
  +0.21% D1, +3.12% D2, -1.02% D3, -0.89% E4 (all GBR calibrated in all folds;
  GBR exploratory reference thresholds 0/4). H2 Greek increment is similarly unsupported (ridge
  +0.43% / -2.50% / -3.43% / +1.67%; GBR -0.43% / +0.26% / -0.43% / -0.44%).
- **Calibration:** GBR coverage is 0.761–0.815 in all folds (calibrated).
  Ridge is calibrated in D1/D2 but still uncalibrated in D3 (0.697–0.733) and
  E4 (0.671–0.717); D2 B0 and D3 B0 are uncalibrated.
- Original H1 ridge gate passes 0/4 under v2; exploratory GBR H1 reference thresholds pass 0/4.

### Previous iteration (preserved context)

Before the v2 feature/model iteration, the 497-session run had H1 ridge
increments D1 +23.29%, D2 +20.46%, D3 +20.42%, E4 +17.32%, but B1 EWMA beat
B2 ridge full in all four folds and D3/E4 ridge intervals were uncalibrated;
overall was INCONCLUSIVE (1/4 primary passes). That result is superseded by
v2; the pre-2026-extension reports remain archived under ignored
`artifacts/_archive_20261228_pre_2026_extension_*`.

### Reports and hashes (ignored `artifacts/`)

`report_hash` is the canonical payload hash; file SHA-256 is shown separately.

- `artifacts/real_research/D1_evaluation.json`
  `4921970e33833ec5aed7e273ecd48cfc5e5caa4a4dc8d5da61be991f4f1cb724`
- `artifacts/real_research/D2_evaluation.json`
  `08ea489d89c1048a9bcb587d1e279c5f0462d009f2fa414376e5feb14f265c30`
- `artifacts/real_research/D3_evaluation.json`
  `6417fb194954106a9a22b3bbf0472e12278c6eff1df8e2caff2f505691ee44ca`
- `artifacts/real_research/E4_evaluation.json`
  `ce49a9db04745a1c20163130b0682ea4fe694ade9da91aae10a8e54eb89bee4a`
- `artifacts/real_research/pilot_report.json` report_hash
  `55f4f41ea89423e82cf4e7f5971d8bf4e27f4139a6cd392bc95f7c83037b1f21`;
  file SHA-256 `33e2ee8e2f0f9ea93bd1cf17af5e9170f4dc4bbfd2bf919a921b89d3bfa6e597`
- `artifacts/research/walkforward_real.json` report_hash
  `534c4a49fea323b20b4f81873fb8e0f653ea536b5d3b4574ce41e32325265e11`;
  file SHA-256 `f0802d871478b98a78e414bc063ee511fe204a3edeacbeea4a7618c0b0183e11`
- `artifacts/research/development_report.json` report_hash
  `e3e5a642c9eb8fc501e117842a82537788fc916b16110e59d7325128a03e2fb6`;
  file SHA-256 `93c75c4aa0a6d25d074c399538f8b9995c628cd6bbf9b8edb537c33d969800e7`

## Serious restricted JEPA vs B3 test (E6, post-E5)

After the frozen E5 result, a separate pre-registered JEPA test was run on a
fresh post-E5 window E6 (2026-10-01..2026-12-28; 61 sessions, 60 evaluation
days after embargo; E6 raw files 366/366 complete). The protocol is
`research/JEPA-SERIOUS-TEST-PROTOCOL.md` (config
`configs/real_research_jepa.json`, code revision `bd70839`).

Result: **NOT_SUPPORTED** (`scientific_pass=false`). JEPA finetuned pinball
loss 0.29309 vs matched B3 supervised 0.23227 (relative −26.19%, 95% CI
[-0.0967,-0.0239], p=0.9989); JEPA collapsed to effective rank 1.267 on all
three seeds; coverage calibrated (JEPA 0.842, B3 0.755). E6 tabular baselines
on the same rows: B1 persistence 0.24785, B2 ridge full 0.20933, B2 GBR full
0.22774. Details/hashes: `research/JEPA-SERIOUS-TEST-RESULT.md`
(report hash `314b68ef...`, file SHA-256 `7f9c01d5...`). E5 is preserved as the
prior frozen tabular study (`research/PROSPECTIVE-V2-E5.md`).

## Remaining limitations

The study uses option-Greek `underlying_price` observations (not verified OHLCV
bars), has no provider publication/availability timestamps, uses first-order
Greeks only on a near-ATM 4-strike chain, and treats OI as matched on available
contracts only. The restricted baseline suite includes B0/B1/ridge/HistGB-GBR
but omits B3 neural and JEPA models. It does not resolve ADR-002 canonical gaps,
does not unlock sealed holdout F, and is not a G0/G1/G2 scientific pass. Do not
infer stock OHLCV from Greek `underlying_price`.
