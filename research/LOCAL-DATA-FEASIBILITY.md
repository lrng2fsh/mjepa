# Existing local data: read-only research feasibility (2026-12-28)

## Authorization and method

The operator attests that local storage, derived features and training are
permitted while the ThetaData membership is active. The scoped record is
`configs/data_rights_operator.json`, with review due 2026-12-31. This report
uses aggregate metadata from the existing `C:\Work\Trading\Data` DuckDB
catalog and the ignored local probe under `data/real_pilot_probe/`. After
explicit operator instruction in chat to use the active subscription, 90
bounded ThetaData SDK option requests were made locally (one-day probe plus
nine additional XNYS sessions; ten sessions × three assets × three
capabilities, under the 100-request config cap). Raw files remain ignored
under `data/real_research_raw/`; no sealed-holdout access occurred. The
tracked `configs/v1.json` remains synthetic-only.

## Coverage observed

| Source | Coverage | Fit to selected ADR-001 pilot |
| --- | --- | --- |
| Shared `spx_1m` | 294,525 price observations, 765 sessions, 2023-12-01 to 2026-12-18 | SPX index, not the selected SPY/QQQ/NVDA ETF universe; price observation is not an OHLCV bar. |
| Shared `quotes_5m` | 14,950,243 overlay and 1,515,514 regime rows, both labeled SPX, across roughly 2,790 sessions | Selected SPX/SPXW contracts, not a full ETF option surface. Index/settlement conventions require a separate protocol. |
| ETF probe, 2024-01-02 | SPY 17,380, QQQ 17,380, NVDA 4,740 quote rows; corresponding Greek rows 53,720 / 48,980 / 30,020 | One session per asset; insufficient for the 20-session G0 pilot or train/validation/calibration/evaluation roles. |

For the one-day ETF probe, all quote rows had an exact
`symbol/expiration/strike/right/timestamp` match in the Greek table. The
positive, non-crossed quote fractions were 0.9833 (SPY), 0.9761 (QQQ), and
0.9873 (NVDA). Each asset had 79 distinct quote and Greek timestamps, with no
timestamp parse failures. All Greek rows had a positive `underlying_price` and
an `underlying_timestamp` no later than the Greek timestamp. These are
structural checks only; they do not establish conservative publication time,
full-session usable coverage, feature validity, or predictive value.

This inventory is reproducible with:

```powershell
python -m mjepa.data.theta_probe_audit --probe-root data/real_pilot_probe --scope-id theta_v3-operator-authorized-local-2026-12-28
```

The audit verifies each raw file against its ignored manifest hash, checks
the recorded manifest scope id, and prints aggregate counts only. Entitlement
gates are not enforced in the current research branch; the operator-attested
scope remains recorded in `configs/data_rights_operator.json` for lineage. The
audit explicitly marks rows ineligible for decisions because provider
publication/availability time has not been established. The first-order Greek response also lacks gamma,
rate and dividend yield required by the canonical Greek schema, so the probe
cannot be silently coerced into that schema. See
`research/ADR-002-real-data-canonical-gaps.md` for the resulting design choice.

## Research decision

Keep the selected SPY/QQQ/NVDA pilot separate from the shared SPX history.
Use the existing one-day probe to implement and test a point-in-time canonical
adapter and coverage audit without new network calls. The shared SPX data can
support a separate exploratory index study only after its instrument and
settlement rules are specified; it cannot stand in for the ETF pilot or G0.

The full 20-session, three-asset, three-capability plan entails 180 SDK
requests, exceeding the current 100-request cap. Ten sessions have been
collected locally: January 2, 3, 4, 5, 8, 9, 10, 11, 12 and 16, 2024. The
remaining 10 sessions would need 90 more requests and a raised cap. No
scientific gate is passed by this inventory.

An exploratory restricted pilot now runs on the ten local sessions:

```powershell
python -m mjepa.cli research real-pilot --config configs/real_research.json
```

It builds 5-minute option-derived features from first-order Greeks, quotes and
OI, trains/calibrates on chronological train/calibration sessions only, and
evaluates B0/B1/ridge baselines on four held-out evaluation sessions. The
report is written under ignored `artifacts/real_research/pilot_report.json`
and explicitly marked `INCONCLUSIVE` / `REAL_RESTRICTED_EXPLORATORY_SMOKE`:
underlying prices come from option-Greek `underlying_price` (not verified
OHLCV), provider publication/availability timestamps are not supplied, and
four evaluation sessions are far below the 60-session scientific gate.
Do not infer stock OHLCV from Greek `underlying_price`.
