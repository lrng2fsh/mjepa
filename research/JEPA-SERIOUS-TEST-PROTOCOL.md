# Pre-registered restricted JEPA vs matched supervised B3 test (2026-12-28)

Status: frozen before collecting or scoring fold E6 (2026-10-01..2026-12-28).
Config: `configs/real_research_jepa.json` (based on the frozen E5 config with
new fold E6). Sealed F (`2025-07-01..2026-01-01`) remains untouched. E5
(2026 Q3) was already frozen and scored separately for the tabular v2 study in
`research/PROSPECTIVE-V2-E5.md`; JEPA uses the fresh E6 window after E5, not
E5 outcomes.

## Hypothesis and primary contrast

H3/JEPA on restricted real options features: masked-latent JEPA pretraining on
the prior 12 decision-step (60-minute) sequence improves 30-minute log-RV
quantile pinball loss over a **matched supervised B3** with the same temporal
encoder and quantile head, trained from scratch on the same train rows.

Primary evaluation fold: **E6** — evaluation 2026-10-01..2026-12-28 (61 XNYS
sessions, 60 after the one-session embargo, exactly meeting min_eval_sessions=60;
new post-E5 period not used in earlier model iterations). Train/validation/
calibration same as D3: train 2024-01-01..2025-02-01, validation
2025-02-01..2025-03-01, calibration 2025-03-01..2025-04-01. No F access.

## Fixed data and features

- Raw local `data/real_research_raw` (existing sessions plus the new E6
  sessions 2026-10-01..2026-12-28 fetched with
  `scripts/collect_theta_research.py`, Greek bid/ask + first-order Greeks + OI,
  `strike_range=2`, 5-minute grid, XNYS open/close filtering, DTE 1..21).
- v2 feature vector (18 features: 8 price/log-vol persistence, 6 option/IV
  term/skew/IQR, 4 quote/OI, 3 Greeks) plus 3 asset one-hot dimensions = 21
  input dimensions; sequence length L=12 decision rows (60 minutes).
- Train-only median imputation and mean/std scaling (clip ±8); no global
  normalization or eval leakage.
- Target: Y_6 = log(max(sum of next 6 five-minute log-returns squared, 1e-12)),
  same-session.

## Models (fixed before E5 scoring)

- Temporal encoder: 1-layer GRU, hidden 64, input 21 (`batch_first=True`).
- JEPA: context encoder sees random contiguous masking of 3 of 12 steps
  (mask token learned vector); EMA target encoder (0.99→0.999) sees full
  sequence; predictor MLP 64→64→64 predicts target latent at masked steps with
  SmoothL1 + small variance/covariance regularizer; then attach quantile head
  and fine-tune ecoder+head with pinball loss (lower LR).
- B3: same GRU encoder + same monotone quantile head, trained from scratch with
  pinball loss; same parameter capacity for encoder+head.
- Quantile head: q50=linear output; q10/q50/q90 monotone via softplus widths;
  trained with mean pinball at τ=.1,.5,.9.
- Optimizer AdamW, fixed seed list [42,43,44], fixed epochs/learning rate,
  validation split chooses checkpoint (no E5 tuning).
- Calibration: per-asset conformal widening and median shift fitted on the
  calibration split only, applied before E5 scoring; no E5 retuning.

## Decision rule

- Pre-registered primary: seed-42 JEPA vs seed-42 B3 paired daily pinball loss
  on E6; supporting metric median over seeds 42/43/44.
- Success requires E6 >=60 evaluation days, relative improvement >=2%,
  paired 95% CI lower bound >0, no encoder collapse (effective rank >=8,
  median feature std >=0.05, mean pairwise cosine <=0.98), and central-80%
  coverage within 0.75–0.85 for the JEPA forecast. Otherwise report
  NOT_SUPPORTED or INCONCLUSIVE; negative results are preserved.
- Secondary report: vs E6 tabular baselines (B1 persistence/EWMA, B2 ridge,
  B2 GBR) computed on the same rows; no claim of G0/G1/G2 and no sealed
  holdout F unlock.

## Outcome recorded after the frozen E6 run (2026-12-28)

Status **NOT_SUPPORTED** (`scientific_pass=false`): E6 completion 366/366 files,
61 sessions, 60 evaluation days, 8,784 rows. JEPA finetuned pinball 0.29309 vs
matched B3 0.23227; relative improvement -26.19%, paired 95% CI [-0.0967,
-0.0239], p=0.9989. JEPA encoder collapsed on all seeds (effective rank
1.262-1.300 < 8). Coverage calibrated (JEPA 0.842, B3 0.755). E6 tabular
baselines: B1 0.24785, B2 ridge full 0.20933, B2 GBR full 0.22774. Full record:
`research/JEPA-SERIOUS-TEST-RESULT.md`; report hash
`314b68efc722e4b5459fe0986c04b41a3a81b767332ad6163e77e142cd906796`.
