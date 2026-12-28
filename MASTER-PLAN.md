# Master execution plan

The engineering skeleton is designed for low-cost coding agents; scientific decisions are reviewed independently. There is no authorization to spend or query a paid provider included with this package.

## Priorities and gates
| Milestone | Objective | Entry | Gate/exit |
|---|---|---|---|
| M00 | Repository, reproducibility, config and synthetic fixtures | none | CPU clean run + spec validator |
| M01 | Data rights, discovery and minimal provider adapters | M00 | rights manifest confirmed for real data; otherwise synthetic only |
| M02 | Point-in-time ingestion, canonical data and splits | M01 | causality and coverage audit; approved data or blocked research |
| M03 | Greeks, surface construction and features | M02 | numerical/mask/units tests plus sample audit |
| M04 | Forecast labels, baselines, evaluation harness | M03 | reproducible labels and baseline evidence |
| M05 | Representation & tokenization experiments | M04 | train-only vocabulary fit; retrieval audit |
| M06 | JEPA implementation, collapse controls & probes | M04,M05 | CPU synthetic tests; gradient and collapse review |
| M07 | Main walk-forward experiment | M04–M06 | scientific gate G1/G2; may be negative |
| M08 | Asset/regime intelligence & historical memory | M07 | optional G3 improvement, no scaling on failed core |
| M09 | Probabilistic paths and option-market simulation | M07 | optional scenario validation, no arbitrage claims |
| M10 | Economic evaluation and FFA integration contract | M07,M09* | G4 economic test; paper only |
| M11 | Decision plug-ins, optional Jev | M10 | G5 added value and rights |
| M12 | Registry and bounded research loop | M07 | immutable trials/reviewer workflow |
| M13 | Batch API and minimal Studio | M07,M12 | correct versioned results; research display |
| M14 | Deployment/live shadow monitoring | M10,M13 | paper/shadow only; operator-controlled |
| M15 | Scale/new modalities and assets | M07,M10,M12 | G2 + G4 positive, approved licensing and budget |

* M10 primary historical economic test can use direct forecasts without M09; scenario pricing is an optional branch. Do not block the minimal economic experiment on path generation. M08, M09 and M11 are conditional and separately scoped; M13 can remain a lightweight offline CLI/report. M14 production is not live orders. If no real data rights, engineering work may proceed with synthetic fixtures but scientific/economic gates remain BLOCKED.

## Execution lanes
- **R0 (cheap):** M00, M01 synthetic adapters, M02–M06 on generated fixtures. Results prove mechanics only. Baselines first; no deep model before correct splits.
- **R1 (research):** M01 licensed pilot; M02–M06 real-data development; M07 preregistered experiment with one locked test. If G1/G2 fail, no market-world-model scale, no commercial promise; keep a winning simpler model if any.
- **R2 (conditional):** M08–M10, economic check, scenario generation separate. Prefer actual historical quotes to simulated mark-to-model profit.
- **R3 (optional):** M11–M15 only if justified. M12 may build minimal experiment registry earlier, no autonomous model promotion.
- All cards have commands; initial M00 CLI stubs should reject unsupported subcommands clearly. Subsequent tasks implement their named commands.

## Reviewer checklist (each milestone)
1. Inspect diff vs card and authorized paths; reject hidden dependencies and large unrelated edits.
2. Run commands in fresh environment; compare golden fixtures. Check failed/skip counts, peak RAM/VRAM and cost.
3. Verify timestamp, license and split lineages; no payloads sent to external coding agents.
4. Review numerical assumptions, actual metric table and uncertainty; validate negative-result and missing-data handling.
5. Approve scope and status in a separate review record. Strong model review for M01–M04, M06–M11, M15. No scientific pass based on synthetic evidence.
6. Handoff next task only when approved; do not let an agent self-approve its own scientific experiment.

## Pre-registration and budget
Choose exact data permissions, time bounds, assets, eligible observations, metrics, folds, baselines, trial caps and compute cap before scoring test. Proposed locked cohort: SPY, QQQ, NVDA, MSFT, TSLA; minimum pilot SPY/QQQ/NVDA if rights/coverage permit; use same cohort for comparisons. Use 2024-01-01 through 2025-12-31 (calendar range, sessions only) with 2025-07–12 untouched final period; all five-minute bars in regular session. A handoff may specify a smaller synthetic/pilot subset, but real evaluation must match the preregistration. Never silently replace symbols with good performers.
Cap initial incremental spend $500, start $0–$150, operator explicitly authorizes each paid action. Licensing may invalidate this budget entirely. Engineering estimates are not GPU procurement advice. See docs/12-INFRASTRUCTURE.md.

## Canonical evidence paths (local, restricted artifacts ignored)
```text
artifacts/<run_id>/
  manifest.json             # data, splits, config and code fingerprints
  metrics.json             # fold, horizon, asset, seed, paired baseline
  predictions.parquet      # immutable as-of forecasts; actuals kept separate
  calibration.json
  quality.json
  logs.txt                 # sanitized, no provider records/secrets
  review.md
  checkpoints/             # rights-propagating, optional
research/hypotheses/       # sanitized preregistration and conclusions
research/status.json       # explicit gate approvals and evidence paths
```
Use local git for code only. No requirement for distributed execution or paid orchestration. Keep tests and test fixtures in repo (synthetic only).
