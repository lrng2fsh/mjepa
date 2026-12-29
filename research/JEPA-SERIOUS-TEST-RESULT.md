# Serious restricted JEPA vs B3 test — E6 outcome (2026-12-28)

Protocol: `research/JEPA-SERIOUS-TEST-PROTOCOL.md`
(protocol SHA-256 `9d5e0f84975223daa6b282412441ddc1a0d6dcfe5f3adea9fd0e3d262dd0f2ff`)
Config: `configs/real_research_jepa.json`
(config SHA-256 `7db63b644595cf2b56d7a3f7a8ec896bd551a07f9f40a8eaafe27c312718cf45`)
Code revision: `bd70839e3602251f8426f17449c7553f568f7cae`
Evaluation fold E6: 2026-10-01..2026-12-28 XNYS sessions (61 raw, 60 after
one-session embargo), new window after frozen E5; sealed F untouched.

## Data coverage

- E6 raw coverage complete: 366/366 required Greek/OI files present for
  61 sessions × 3 assets; no missing sessions.
- E6 sequence counts: train 40,476; validation 2,700; calibration 3,000;
  evaluation 8,784 across 60 evaluation days.
- Raw manifest at scoring: dates 622, files 3,777,
  SHA-256 `7f8d7f64d0986736e203dfec08170aa59911a2082dcd3cf3c54944f148725f7d`.

## Frozen protocol result

**Status: NOT_SUPPORTED. `scientific_pass=false` (no G0/G1/G2 claim).**

| Criterion | Result |
| --- | --- |
| E6 >=60 evaluation days | PASS (60 days; 8,784 rows) |
| JEPA vs matched B3 >=2% relative improvement | FAIL (relative **−26.19%**) |
| Paired 95% CI lower bound > 0 | FAIL (CI `[−42.17%, −10.04%]` relative; p=0.9989) |
| No encoder collapse | FAIL (effective rank **1.267** < 8; all 3 seeds collapsed) |
| Central-80% coverage 0.75–0.85 | PASS (JEPA 0.842; B3 0.755) |

Primary comparison (seed 42, matched supervised B3):
- JEPA finetuned pinball loss **0.29309** (coverage 0.842).
- B3 supervised pinball loss **0.23227** (coverage 0.755).
- Paired mean difference (B3 − JEPA) **−0.06082**; relative **−26.19%**;
  95% CI `[−0.09670, −0.02390]`; one-sided p=0.9989; 10k resamples, block 5.

All three seeds gave the same direction and collapse:
- seed 42: JEPA 0.29309 vs B3 0.23227 (rel −26.19%), rank 1.267
- seed 43: JEPA 0.37606 vs B3 0.22597 (rel −66.42%), rank 1.300
- seed 44: JEPA 0.31525 vs B3 0.24730 (rel −27.48%), rank 1.262

Secondary E6 baselines computed on the same rows:
- B1 persistence 0.24785; B2 ridge full **0.20933**; B2 GBR full 0.22774.
- JEPA (0.29309) is worse than all three; B3 (0.23227) beats B1 but not
  ridge/GBR full. This also confirms the v2 finding that a well-specified
  price-only/nonlinear baseline is strong.

Parameter counts: B3 encoder+head trainable 21,635; JEPA finetuned encoder+head
21,635 (matched); JEPA pretraining additional predictor+mask token 25,624.

## Artifacts and hashes

- `artifacts/jepa_serious_test/E6_report.json` report hash
  `314b68efc722e4b5459fe0986c04b41a3a81b767332ad6163e77e142cd906796`;
  file SHA-256 `7f9c01d5daf359224e66a36cb735569ba0761b849384d55450e1b1b4005235cf`.
- Ignored raw data only under `data/real_research_raw/`; no raw licensed
  records in Git.

## Interpretation

This restricted small-GRU masked-latent JEPA implementation did not help and
collapsed to near rank-1 representations on all seeds; the matched supervised
B3 was substantially better. This does not test the canonical V1
surface-patch JEPA architecture, and it is not evidence that all JEPA variants
fail. It does establish that this pre-registered restricted sequence JEPA
implementation is **NOT_SUPPORTED** and must not be promoted or tuned on E6.
Any further JEPA work requires a new architecture question and a fresh
untouched evaluation window; E5/E6 are now used development evidence.

## Post-run documentation correction (2026-12-29)

The frozen protocol describes 18 numeric features and 21 total input
dimensions. That count was an arithmetic error: the committed `FEATURE_NAMES`
contains 21 numeric features (8 price, 6 IV, 4 quote/OI, 3 Greek), and the
sequence builder appends 3 asset indicators, for 24 actual input dimensions.
The model constructs its input size from the sequence tensor at runtime; the
E6 run used the 24-dimensional tensor. This correction changes no data,
weights, criterion, score or frozen protocol hash.
