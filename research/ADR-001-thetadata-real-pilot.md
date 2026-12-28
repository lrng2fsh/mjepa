# ADR-001 — ThetaData local real-data access and bounded pilot (ACCEPTED: ENGINEERING PATH)

Status: **ACCEPTED FOR ENGINEERING; RESTRICTED LOCAL STUDY EXECUTED, G0 BLOCKED**.
Date: 2026-12-28
Author: implementation agent (operator authorized local investigation/probe).

## Execution update 2026-12-28

After explicit operator instruction in chat to fetch the necessary data, remove
blocking request gates and run the required evaluations, 497 XNYS sessions
(2024-01-02..2026-06-30) were collected locally for SPY/QQQ/NVDA (374 dev
sessions + 123 post-F 2026 H1 sessions; 2,911 final-pass requests, 0 failures;
`max_pilot_requests=5000`, concurrency 5, ignored raw files under
`data/real_research_raw/`). First-order Greeks were fetched with
`strike_range=2` (4 near-ATM strikes) and Greek bid/ask used for quote fields;
stock intraday OHLC and second-order Greeks remain unavailable under the current
subscriptions. After independent review corrections (XNYS open/close filtering
of early-close rows, configured one-session embargo, same-session expiry
exclusion, pre-open OI filtering, per-asset B0/B1, B1 EWMA, calibration and
primary-H1 significance gates, provenance-hash verification) and a v2
feature/model iteration (log-vol persistence, IV term/skew/IQR, per-asset ridge
and HistGB GBR), restricted D1/D2/D3/E4 evaluations have 63/59/61/122
evaluation days and report **INCONCLUSIVE / INCONCLUSIVE_INSUFFICIENT_DAYS**
(`dev_gate_met=false`, `scientific_pass=false`): D2 falls to 59 days after
embargo (<60); B2 ridge/GBR now beat B1 baselines in all folds and GBR is
calibrated, but option increments shrink with the stronger price-only baseline
(ridge H1 +2.25%/+8.12%/+14.71%/+9.09%, GBR H1 +0.21%/+3.12%/-1.02%/-0.89%),
H2 Greeks are unsupported, and D3/E4 ridge intervals remain uncalibrated.
Primary gate passes 0/4. Canonical G0 gaps in ADR-002 remain open; sealed
holdout F was not accessed and cloud/external/export/orders remain prohibited.

## Decision recorded 2026-12-28

The operator approved resolving ADR-001 in chat ("Ok resolved adr-001 then").
Adopt alternative B: a guarded direct ThetaData SDK adapter for a bounded,
local SPY/QQQ/NVDA 20-session options pilot. Keep the existing synthetic-only
configuration and tests as the default. Add a separate explicit real-data
profile and rights scope; never infer permission from an installed SDK or a
working subscription.

The pilot uses quote/Greek/OI data within verified options entitlements. Stock
5-minute OHLC is unavailable under the observed subscription. An adapter may
expose option-Greek `underlying_price` as an explicitly sourced point-in-time
price observation for coverage analysis; it must not label that value as OHLC,
invent volume, or use it to satisfy any bar-dependent gate without a separate
approved protocol. No subscription upgrade or paid action is approved.

This decision authorizes mock-tested adapter, schema, rights, quota and audit
engineering. The operator subsequently attested that local storage, derived
features and training are allowed while membership is active; this is recorded
in `configs/data_rights_operator.json`. Existing local data may be inspected
and used for research within that scope. **New live requests and G0 are not
approved by this ADR.** A specific bounded execution plan and coverage audit
remain necessary. Cloud, external transfer, export, orders, and sealed-holdout
unlock remain prohibited.

## Context and conflict

- Operator asked to inspect `C:\Work\Trading\Data` and
  `C:\Work\Trading\fishingforalpha-legacy` for ThetaData access and to proceed.
- Findings (no secret values recorded):
  - `C:\Work\Trading\fishingforalpha-legacy\backend\.env` contains
    `THETADATA_API_KEY` (present, never copied to MJEPA/Git/logs). Schwab keys
    are also present and are outside this scope.
  - Legacy venv has `thetadata==1.0.18` (Apache-2.0). `ThetaClient` uses direct
    authenticated HTTPS auth then gRPC to `mdds-01.thetadata.us:443`; no local
    Theta Terminal process is needed.
  - Bounded local probe (9 requests total, raw output only under ignored
    `mjepa/data/real_pilot_probe/2024-01-02/`):
    - `stock_history_eod("SPY", 2024-01-02..05)` returned 4 rows.
    - `option_list_expirations` worked for SPY/QQQ/NVDA.
    - 2024-01-02 wildcard-expiry option history for SPY/QQQ/NVDA:
      quotes and first-order Greeks returned valid rows, all with finite
      `implied_vol`/`underlying_price`; OI returned daily rows.
      SPY quotes 17,380 rows, QQQ 17,380, NVDA 4,740; SPY Greeks 53,720,
      QQQ 48,980, NVDA 30,020. Two-sided valid quote fractions ~0.976–0.987.
    - `stock_history_ohlc` (5m) was denied:
      `PERMISSION_DENIED ... FREE subscription` for stock endpoints.
      Options subscription is active; stock/intraday entitlement is not.
  - Legacy shared store `C:\Work\Trading\Data` contains existing real
    ThetaData-derived SPX/SPXW histories (2017–2026) under `sources/quantforge`,
    `sources/legacy`, `market/`, `execution/`, and `catalog.duckdb`; README
    documents the schema and migration. Raw data is not copied into Git.
- Conflict: MJEPA config currently enforces `mode=synthetic`,
  `limits.allow_real_data=false`, `allow_cloud=false`,
  `allow_external_decisions=false` and `configs/data_rights.json` remains
  `BLOCKED_REAL_DATA` with tests asserting that state. The direct ThetaData
  SDK route also differs from the M01 ThetaTerminal v3 loopback HTTP route.
  Existing vendor written terms/retention confirmation is not on file,
  although operator authorized local investigation/probe in chat.

## Accepted implementation scope

Implement the selected **local real-data pilot** engineering path:
1. Keep synthetic defaults/tests intact; add an explicit operator-approved
   real-data configuration/physical path (or separate local runner) rather
   than silently flipping M00 safety defaults.
2. Use rights scope `theta_v3-operator-authorized-local-2026-12-28`
   for operator-attested local storage/training/derived research while
   membership is active; cloud/external/export/orders remain prohibited.
   Recheck membership at the manifest review date and record any account terms
   later provided. Rights approval alone does not establish G0 coverage.
3. Add a guarded direct ThetaData SDK fetcher (or keep it in a separate
   trusted local worker) with hard request/disk/time caps, raw ignored storage,
   lineage/hashes, and no credentials in logs/Git. Pin `thetadata` and its
   transitive CPU dependencies only if integrated into the MJEPA environment.
4. Choose the pilot scope: proposed SPY/QQQ/NVDA 20-session 5-minute options
   pilot at first; resolve stock intraday entitlement by either (a) upgrading
   stock subscription separately, or (b) explicitly documenting a restricted
   underlying-price source from option Greek `underlying_price` snapshots
   without inventing OHLC/volume. No silent fallback to synthetic paths.
5. Materialize only authorized point-in-time canonical data and run audit,
   coverage, and G0 checks; do not unlock F or claim scientific G1/G2/G3/G4.

## Alternatives and evidence

- **A. Use existing `Data` shared store (SPX/SPXW):** rich history already
  available, but universe/scope differs from MJEPA config and schema migration
  to MJEPA canonical fixtures is nontrivial; needs separate universe decision.
- **B. Direct ThetaData SDK bounded pilot (preferred):** confirmed local
  options access and quote/Greek/OI schemas; needs stock entitlement decision
  or documented restricted underlying-price handling.
- **C. Theta Terminal v3 loopback HTTP route (existing M01 plan):** requires
  running local Theta Terminal and compliant rights manifest; not currently
  running and not evidenced in probe.
- **D. Continue synthetic-only:** safe baseline; does not answer operator's
  request to use available ThetaData access.

## Consequences (scientific validity, data rights, budget)

- Real options data can support G0 pilot evidence only after a point-in-time
  coverage measurement and protocol review; synthetic results remain non-evidence.
- Existing subscription is live; bounded requests are being used, but no new
  paid upgrade/purchase is authorized. Stock OHLC denial blocks a fully
  vendor-native intraday underlying bar series unless subscription is expanded
  or an explicit restricted-price adapter is approved.
- The operator confirms local storage, derived features and training are
  permitted while membership remains active and points to existing
  ThetaData-derived files in `C:\Work\Trading\Data`. This is recorded as an
  operator attestation, not a claim that the account agreement text was
  supplied. Reuse the store without copying its contents into Git.
- Raw probe files remain ignored under `data/real_pilot_probe/`; manifest
  `data/real_pilot_probe/probe_manifest.json` records counts/hashes, not
  credentials. No cloud/external transfer or broker order path.
- Existing M07/G0 blocker remains until the selected path produces approved
  20-session coverage; no claim of scientific or economic validity.

## Contracts/tests to change (if accepted)

- Add/approve a real-data config/profile and rights manifest policy without
  weakening synthetic-default tests or sealed F guard.
- Add direct SDK fetcher/pilot audit tests with mock transport and no-network
  unit tests; add rights/expiry/request-cap/secret-redaction tests.
- Add canonical raw adapter/schema mapping for real ThetaData rows (including
  explicit handling/absence of stock OHLC and provenance of derived prices).
- Keep forecast/experiment/economic contracts unchanged; no trading endpoints.

## Does this invalidate existing holdout? New evaluation needed?

No existing synthetic evidence or holdout F is touched. Any real-data scientific
result requires its own approved point-in-time dataset and untouched holdout;
do not reuse synthetic outputs or unlock F.

## Reviewer approval and date

Operator approved the engineering path in chat on 2026-12-28 ("Ok resolved
adr-001 then"). The operator separately confirmed membership-based local
storage, derived research and training. Branch `feat/remove-entitlement-gates`
removes operational entitlement gating from the provider, registry, API and
research-report paths while retaining rights scope lineage and the separate
`configs/real_research.json` profile; `configs/v1.json` remains synthetic-only.
This ADR does not claim G0 and does not authorize cloud/external transfer,
export, orders, or sealed-holdout unlock.
