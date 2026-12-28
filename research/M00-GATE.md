# Gate review — M00 (proposed engineering gate)

Gate/milestone: M00 Bootstrap / repository, reproducibility, config and synthetic fixtures
Engineering pass? Actual commands/logs: Proposed PASS; see `templates/HANDOFF.md` for actual command output summaries and elapsed times. `pytest -q` = 52 passed, 0 failed, 0 skipped; `ruff check .` = All checks passed; `mypy src/mjepa` = Success: no issues found in 10 source files; spec validator PASS. Review follow-up checks: milestone-specific gate approval, disk quota/free-space fail-closed staging, and fixed listing-period option strike sets all covered by tests.
Real data authorized? Evidence: No. Synthetic only (`mode=synthetic`, `provider=synthetic`); no rights manifest; real-data/cloud/external-decision permissions and holdout remain false.
Scientific status (not applicable / negative / inconclusive / pass): Not applicable — synthetic mechanics/engineering only; no market or scientific validation claimed.
Preregistered criteria and measured result with confidence intervals: M00 engineering acceptance only: CPU clean reproducible commands, explicit synthetic manifest, no paid calls, deterministic fixture hash, tests for error paths. All met; no statistical/scientific metric evaluated.
Coverage by asset/day and exclusions: Synthetic fixture covers SYN_A/SYN_B/SYN_C for 3 default sessions (60 max optional); 2 missing/crossed/stale/age-unknown mask cases tested; no real coverage claim.
Comparator, seeds, sample counts, trial count, costs: Synthetic seed 42 (`signal` default; `null` also tested); golden smoke row counts 702 bars, 25,710 option quotes, 693 leakage sentinels; spend $0; no provider requests.
Causality, embargo, train-only fit checks: No model fitting/features yet. Synthetic causal rows have `available_ts <= event_ts`; leakage sentinel is separate future-only (`available_ts > decision_ts`) and asserted not in causal rows; OI is prior-session at session open. Chronological fold validation is checked by config validator.
Calibrated? Economic sensitivity? (if applicable): Not applicable (no forecasts/calibration/economic test in M00).
Unresolved limitations: Independent reviewer decision pending; Python pinned to 3.12.x; torch/GPU not installed (optional, CPU baseline); real-data rights gate not started (M01 blocked until approved).
Reviewer's disposition: APPROVED by operator on 2026-12-28 ("Looks good continue") for M00 engineering gate only; independent scientific/rights review not implied.
Approved next scope: M01 engineering scope (synthetic/mock path only; real-data research gate remains BLOCKED_REAL_DATA).
