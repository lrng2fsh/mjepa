# ADR-002 — real ETF canonical data gaps (PROPOSED)

Status: **PROPOSED / BLOCKED for canonical V1; restricted option-derived study executed**.
Date: 2026-12-28; updated 2026-12-29.

## Current decision evidence (2026-12-29)

The local restricted ETF archive now has **622 XNYS sessions** through
2026-12-28, with no sessions from sealed F. The E5 v2 option-feature test
failed its frozen calibration criterion; the separate E6 small-GRU JEPA test
lost to matched supervised B3 and collapsed on all three seeds. See
`research/PROSPECTIVE-V2-E5.md` and `research/JEPA-SERIOUS-TEST-RESULT.md`.
Stop tuning those implementations on E5/E6. These results do not validate or
invalidate the canonical V1 surface-patch JEPA, because the required source
semantics and OHLCV inputs remain unresolved.

A read-only audit (`python -m mjepa.data.theta_timing_audit --raw-root
data/real_research_raw`) verified hashes and timing structure across all
1,866 local OI files and a reproducible 90-file monthly Greek sample. The
ignored audit artifact is `artifacts/real_research/theta_timing_audit.json`;
its file SHA-256 is
`e561fc75f4f09ed1db5fbf67a614a9c66ee3c7bd3c6104cc21609158c6a5d4b1`;
raw-manifest SHA-256 is
`7f8d7f64d0986736e203dfec08170aa59911a2082dcd3cf3c54944f148725f7d`.

- **OI:** 515,238/515,238 rows are stamped 06:30 ET on their local session
  date; none are after market open. ThetaData documents OI as prior-day
  interest normally reported by OPRA around 06:30 ET. This supports the
  current pre-open OI filter, subject to a conservative receipt-lag policy.
- **Greek and underlying observations:** all 1,712,404 rows in the monthly
  sample have equal Greek and `underlying_timestamp`; none are invalid or
  future relative to the Greek timestamp. None of the 90 sampled files has
  an explicit publication or `available_ts` column. Equality on the 5-minute
  grid does **not** establish historical provider availability or underlying
  quote freshness.
- **Bars:** the connected local `catalog.duckdb` has zero `md_bars` rows and
  no SPY/QQQ/NVDA `md_instruments` entries. It does not supply the missing
  ETF OHLCV. Existing SPY/QQQ backtest CSVs contain daily close/adjusted
  values, not intraday OHLCV. ThetaData's stock OHLC endpoint documents
  open-time bar stamps;
  a 5-minute bar can only be treated as closed after its 5-minute interval,
  plus any receipt lag. Observed stock endpoint access remains denied.
- **Greek fields:** first-order rows lack gamma. The documented second-order
  endpoint supplies gamma but requires the Pro option tier, and no local
  second-order response was collected. Rate and dividend yield are calculation
  parameters, not response columns in either endpoint; a canonical adapter
  would have to record their effective inputs and conventions separately.

The audit is structural evidence only (`canonical_decision_eligible=false`).
There is still no defensible `available_ts` mapping for historical option
Greeks and no source of ETF intraday OHLCV in the approved local dataset.
Canonical V1 G0 remains **BLOCKED**. No subscription purchase or model retune
follows from this finding.

Official endpoint references: [first-order Greeks](https://www.thetadata.net/docs/operations/option_history_greeks_first_order.html),
[second-order Greeks](https://www.thetadata.net/docs/operations/option_history_greeks_second_order.html),
[open interest](https://thetadata.net/docs/operations/option_history_open_interest.html),
[stock OHLC](https://thetadata.net/docs/operations/stock_history_ohlc.html).

## Update 2026-12-28

Operator instruction authorized local collection and evaluation. A restricted
option-derived study (option-Greek `underlying_price`, first-order Greeks with
`strike_range=2`, Greek bid/ask, OI) now covers 497 XNYS sessions
(2024-01-02..2026-06-30; sealed F 2025-07-01..2026-01-01 untouched) and runs
config-defined D1/D2/D3 plus exploratory post-F E4 folds with 63/59/61/122
evaluation days after the required embargo (see
`research/LOCAL-DATA-FEASIBILITY.md`; overall `INCONCLUSIVE` because D2 has 59
days, primary gate passes 0/4, and D3/E4 ridge intervals remain uncalibrated;
v2 GBR is calibrated but does not show option increments over strong GBR
price-only). It is explicitly labelled restricted (`scientific_pass=false`,
pending independent review) and
does not resolve the canonical V1 gaps below: no verified publication/availability
timestamp, no gamma/rate/dividend fields from second-order Greeks (PROFESSIONAL
subscription denied under STANDARD), and no stock intraday OHLCV (FREE stock
subscription denied). Do not represent it as G0 or as canonical OHLCV data.

## Evidence

The read-only 2024-01-02 SPY/QQQ/NVDA probe audit verifies raw file hashes,
option quote–Greek contract keys and timestamp ordering. It cannot create a
decision-ready canonical V1 dataset:

1. The SDK probe contains provider event timestamps but no verified
   publication/availability timestamp. Historical download time cannot be
   substituted for availability at the decision time.
2. The first-order Greek response lacks gamma, rate and dividend yield fields
   required by `OPTION_GREEKS_SCHEMA`. The installed SDK has a separate
   `option_history_greeks_second_order` method, but its entitlement, output
   schema and timestamp alignment have not been measured.
3. Stock 5-minute OHLC access was denied in the bounded probe. The Greek
   `underlying_price` and `underlying_timestamp` form a price observation,
   not a verified OHLCV bar. The V1 labels and price/volume comparator require
   valid underlying bars.
4. The original probe had one ETF session. Subsequent restricted collection
   expanded to 622 sessions, but did not resolve availability or OHLCV.

## Decision needed before a scientific pilot

- **A (preserves V1):** obtain an authorized point-in-time intraday ETF OHLCV
  source and verify publication lag, corporate actions and licenses. Separately
  verify the second-order Greek endpoint and rate/dividend conventions. Any
  subscription purchase requires explicit operator approval.
- **B (new preregistered question):** use timestamped option-derived underlying
  price observations for a restricted price-only volatility study. This drops
  the volume comparator and changes the preregistered V1 question; define new
  labels, baselines, availability lag and gates before fitting. No synthetic
  OHLCV may be fabricated.
- **C (separate index study):** use the existing SPX/SPXW local history under
  a new instrument and settlement protocol. It is not the approved ETF pilot
  and cannot be substituted into V1 without an ADR.

Until one path is approved, continue structural data audits and mock adapter
work only. Do not represent the current probe as canonical, train on it, or
claim G0/G2. The proposed 36-request stage would expand days but would not by
itself resolve the OHLCV or availability gaps.
