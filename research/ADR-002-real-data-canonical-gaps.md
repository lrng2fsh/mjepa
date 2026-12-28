# ADR-002 — real ETF canonical data gaps (PROPOSED)

Status: **PROPOSED / BLOCKED for canonical V1; restricted option-derived study executed**.
Date: 2026-12-28.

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
4. Only one ETF session is present; G0 needs a measured multi-session pilot.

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
