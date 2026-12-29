# MJEPA — implementation specification kit
**Version 1.0.0 | 2026-12-27 | Research protocol, not a trained model**

Market Joint Embedding Predictive Architecture (MJEPA) is an independent, local-first research engine for learning probabilistic financial-market dynamics. Options-chain structure and Greek behavior are its first specialization. FishingForAlphas is a downstream consumer, not a prerequisite.

## Start here, in this order
1. Read [AGENTS.md](AGENTS.md) and [MASTER-PLAN.md](MASTER-PLAN.md).
2. Read [docs/00-RESEARCH-AND-DECISIONS.md](docs/00-RESEARCH-AND-DECISIONS.md). Do not skip the data-rights gate.
3. Review [docs/01-ARCHITECTURE.md](docs/01-ARCHITECTURE.md), [docs/07-EVALUATION.md](docs/07-EVALUATION.md) and [configs/v1.json](configs/v1.json). These establish the contract BEFORE training.
4. Start with [implementation/M00.md](implementation/M00.md). Give a coding agent just the current task, the linked documents, AGENTS.md and repository state. Do not ask a cheap model to design or execute all milestones at once.
5. Run the prescribed tests, record results in templates, review the diff, commit and stop at the gate. For the next milestone, explicitly approve its entry conditions. Synthetic-only work can continue while license questions are unresolved; real-data ingestion cannot.
6. Where requirements conflict, AGENTS.md and the normative design docs/configs prevail over examples; report a conflict and do not quietly reinterpret.

## What is in this kit
- Research assessment and source catalog with explicit reuse decisions.
- Point-in-time market data, surface, token, model, forecast, evaluation, simulator, decision API, research registry and deployment contracts.
- Machine-readable baseline configuration, milestone dependency/status map, forecast/experiment schemas and acceptance checklist.
- 16 individually executable implementation cards (M00–M15), plus templates for evidence, agent handoff, changes and rights approvals.
- A standard-library-only packaging/sanity checker; run `python scripts/check_spec.py` in this directory.

This is specification scaffolding, **not a functioning MJEPA codebase**. The commands in the implementation cards describe interfaces to be created by those tasks, not existing commands. The kit does not contain market data, trained weights, provider credentials or a backtest. All proposed scientific gates are pre-registration defaults, not demonstrated forecasts or trading results.

## Creating the repository
Extract the contents of this directory to a new empty repository (e.g., C:\work\dev\mjepa); keep filenames intact. Initialize Git, commit the kit, and complete M00 on a feature branch. Use Python 3.11 or 3.12 (pick and pin one after checking GPU compatibility), a virtual environment and CPU-first tests. No external service is required for synthetic fixtures. On Windows use PowerShell: `py -3.11 -m venv .venv`, `.\.venv\Scripts\Activate.ps1`, then `python -m pip install -e ".[dev]"` once M00 provides pyproject.toml. On Unix: `python3 -m venv .venv && source .venv/bin/activate`. Do not force a CUDA driver upgrade; the existing GTX 1060 has an old driver and modern wheels may not support it.

## Agent kickoff prompt
```text
You are implementing one vetted MJEPA milestone, not redesigning MJEPA.
Read AGENTS.md, MASTER-PLAN.md, configs/v1.json, implementation/M00.md
and the references in that card. Inspect the current repository and prerequisites.
Implement only M00, run its acceptance commands, and report actual test results.
Use synthetic data; do not fetch ThetaData or spend money.
Make no architecture changes or dependency additions without an ADR.
Return changed files, tests, artifacts, unresolved limitations, and a proposed commit.
Stop after M00. Do not claim scientific validation from synthetic tests.
```
On later turns replace M00 with the approved next card. Use the same workflow with DeepSeek, Qwen, Codex or another coding model. An independent reviewer must approve high-risk milestones; model identity alone is not a guarantee.

## First research decision
Can causal, point-in-time **option-surface information** improve a strictly held-out 30-minute volatility distribution forecast beyond price/volume, IV-only and same-capacity supervised baselines? Then ask whether JEPA improves performance and economics. If the effect is absent or too uncertain, stop scaling, record negative results, and investigate a bounded number of alternatives. Never manufacture alpha.

Sources and date-sensitive items: [docs/15-SOURCES.md](docs/15-SOURCES.md). This kit is an original design based on published ideas, not a fork or licensed feed.

## Local run instructions — M00 bootstrap (implemented)

M00 provides strict configuration validation, offline environment diagnostics,
a deterministic `SYN_A/B/C` synthetic fixture generator (3-session smoke by
default; 1–160 sessions allowed for rehearsal), JSON status ledger, provenance/hashing helpers,
CPU-only tests and CI. It does **not** contain model training, real-data access,
provider adapters or trading execution.

Tested interpreter: Python 3.12.0 (`requirements.lock` records the tested
dependency closure; runtime dependencies are pinned in `pyproject.toml`).

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python scripts/check_spec.py
python -m mjepa.cli doctor --config configs/v1.json
python -m mjepa.cli config validate --config configs/v1.json
python -m mjepa.cli synthetic generate --config configs/v1.json --sessions 3 --seed 42 --mode signal
pytest -q
ruff check .
mypy src/mjepa
```

### Linux (bash)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python scripts/check_spec.py
python -m mjepa.cli doctor --config configs/v1.json
python -m mjepa.cli config validate --config configs/v1.json
python -m mjepa.cli synthetic generate --config configs/v1.json --sessions 3 --seed 42 --mode signal
pytest -q
ruff check .
mypy src/mjepa
```

The synthetic command writes `data/synthetic/manifest.json` and deterministic
JSONL files (`underlying_bars`, `option_quotes`, `leakage_sentinel`, `events`).
Repeat the same seed/mode/sessions to get the same content and manifest hashes.
Mode `--mode null` generates independent features/returns; `--mode signal`
couples the observable `vol_pressure` feature to subsequent volatility. All
records are fictitious `SYN_A/SYN_B/SYN_C` data; no real provider keys or
network access are used. `data/`, `artifacts/`, logs and checkpoints are ignored
by Git. `doctor` performs no network access and reports torch availability
without requiring a GPU wheel or driver change.

CLI exit codes: `0` success, `2` config/validation error, `3` blocked/rights/
budget/gate error, `4` runtime error. Only implemented commands (`doctor`,
`config validate`, `synthetic generate`, `providers capabilities`,
`providers probe`) are available; unknown/future commands fail rather than
returning mock success. `research/status.json` records the branch and gate
approvals. Fill `templates/HANDOFF.md` and stop at each gate; the next milestone
is not authorized by engineering work alone.

## M01 — provider rights, capabilities and bounded probe (synthetic/mock path)

M01 adds `src/mjepa/providers/{base,rights,theta_v3,synthetic,planner}.py`:
rights manifest parsing/intersection utilities retained for lineage and
audits (operational entitlement gating is not enforced on the current research
branch), synthetic provider factory default, plan-only Theta Terminal v3
loopback URL builder with reviewed CSV fields, strict mock parser, bounded
retry/429/quota logic, sanitized probe summaries and deletion dry-run by
lineage. `configs/v1.json` remains synthetic-only; `configs/real_research.json`
is the explicit real-research profile and `configs/data_rights_operator.json`
records the operator-attested local scope. Cloud/external transfer, export,
orders and sealed-holdout unlock remain prohibited.

```bash
python -m mjepa.cli providers capabilities --config configs/v1.json --provider synthetic
python -m mjepa.cli providers probe --config configs/v1.json --provider theta_v3 --dry-run
pytest -q tests/unit/test_rights.py tests/integration/test_provider_mock.py
pytest -q
```

`providers probe --execute` runs only after the caller chooses the explicit
config/profile and provider; entitlement gates are no longer enforced in the
provider path, while request/quota/response validation and sanitized summary
manifests under `artifacts/probes/` remain. The M01 research gate still requires
point-in-time coverage evidence and a 20-session measured pilot; engineering
success alone is not a scientific result. Use `configs/real_research.json` only
within the operator-attested local storage/research scope.

## M02 — canonical data, as-of snapshots and chronological splits (synthetic path)

M02 adds `src/mjepa/data/{schemas,calendar,store,ingest,asof,audit,splits}.py`:
deterministic Arrow schemas with UTC microsecond timestamps, immutable
zstd-Parquet partitions and manifests, strict raw-to-canonical synthetic
adapter with dedup/quarantine, point-in-time as-of selection with quote
freshness masks and delayed-OI handling, DuckDB SQL audit/coverage reports,
snapshot manifests, and chronological sample-manifest splits with window purge
and one-session embargo. The synthetic canonical path remains the default;
entitlement gates are not enforced on the current research branch, but real-data
canonical ingestion mapping is not implemented (ADR-002), so the restricted real
study uses `real_research.py` directly on ignored raw files.

```bash
python -m mjepa.cli synthetic generate --config configs/v1.json --sessions 80 --seed 42 --mode signal
python -m mjepa.cli data ingest --config configs/v1.json --provider synthetic
python -m mjepa.cli data audit --config configs/v1.json
python -m mjepa.cli splits build --config configs/v1.json --fold D1 --synthetic
pytest -q tests/unit/test_asof.py tests/unit/test_splits.py tests/integration/test_data_pipeline.py
pytest -q
```

Canonical partitions and manifests are written under ignored
`data/canonical/synthetic/`; split manifests/samples under ignored
`data/splits/<fold>_synthetic/`; sanitized audit report under ignored
`artifacts/audit/canonical_audit.json`. Corrupt/invalid raw rows, crossed or
missing quotes, unknown deliverables, out-of-order timestamps and duplicate
key conflicts are recorded in the canonical `quarantine` table rather than
silently dropped or last-write-wins overwritten. `splits build --fold F`
refuses to expose sealed holdout samples while `holdout_unlocked=false`.
Synthetic fixture generation supports up to 160 sessions for rehearsal; the
80-session D1 mapping uses chronological indices with one leading embargo
session for validation/calibration/evaluation. Real-data G0 still requires
independent review plus canonical availability/OHLCV and entitlement upgrades
noted in ADR-002.

## M03 — numerical Greeks, masked surfaces and fold-only normalization

M03 adds `src/mjepa/features/{greeks,surface,context,normalization,dataset}.py`:
analytic European reference and first-order Greeks with invalid-T boundary
masks, bracketed IV solver, known-model/units adapter (unknown conventions
masked), fixed right/moneyness/TTE surface grid with 16 ordered channels,
median cell aggregation, exact masks, prior-grid same-contract IV/mid changes,
12-channel causal context vectors, deterministic train-only robust median/IQR
scalers with clipping/masks, and per-day unnormalized/normalized tensor files
with feature manifests. No missing/unknown values are fabricated; unknown
vendor conventions and unavailable quotes/Greeks/OI stay masked.

```bash
python -m mjepa.cli features build --config configs/v1.json --fold D1 --synthetic
python -m mjepa.cli features audit --config configs/v1.json --fold D1
pytest -q tests/unit/test_greeks.py tests/unit/test_surface.py tests/unit/test_normalization.py
pytest -q
```

Per-day tensors are stored under ignored `data/features/raw/surface-v1/` and
`data/features/<fold>_synthetic/`; the scaler is fit only on training sessions
and the manifest records split/scaler/feature hashes, channel coverage,
price-only denominator and invalid-reason counts. Sealed holdout fold `F` is
never used for fitting; entitlement gates were removed on the current research
branch, while real-data canonical feature/audit paths still depend on the open
ADR-002 canonical mapping gaps. Synthetic surfaces may be sparse relative to
the 25% primary coverage
threshold; the report explicitly records zero/low primary coverage rather than
fabricating populated cells.

## M04 — labels, deterministic baselines and offline evaluation

M04 adds `features/labels.py`, `models/{baselines,calibrate}.py` and
`evaluation/{metrics,bootstrap,walkforward,forecast_contract}.py`: same-session
horizon labels (`R_H`, `RV_H`, `Y_H`, masks, availability) in a separate
immutable table; empirical B0, persistence/EWMA B1, ridge+residual and quantile
gradient-boost B2 baselines across price-only/IV-only/no-Greek/full feature
variants; train/calibration separation, immutable prediction artifacts before
offline target joins, quantile/pinball daily equal-asset metrics, moving-block
paired bootstrap with sensitivity and Holm correction, forecast contract
validation, and INCONCLUSIVE reporting when evaluation days are insufficient.

```bash
python -m mjepa.cli labels build --config configs/v1.json --fold D1 --synthetic
python -m mjepa.cli train baseline --config configs/v1.json --fold D1 --synthetic --model all
python -m mjepa.cli evaluate --config configs/v1.json --fold D1 --synthetic
pytest -q tests/unit/test_labels.py tests/unit/test_metrics.py tests/unit/test_bootstrap.py tests/integration/test_baseline.py
pytest -q
```

Labels are written under ignored `data/labels/<fold>_synthetic/`; model
predictions/manifests and evaluation reports under ignored
`artifacts/<fold>_baseline_synthetic/`. Synthetic D1 has only 19 evaluation
sessions, below the pre-registered 60-session minimum, so the report is
explicitly `INCONCLUSIVE` with `scientific_pass=false`; no synthetic result is
presented as scientific validation. Fold `F` remains sealed and blocked.
Entitlement gates are removed on the current branch; restricted real-data fold
evaluation runs through `research real-pilot` on option-derived underlying price
observations with the ADR-002 caveats recorded in its artifacts.

## M05 — patch tokenizers and representation research

M05 adds `src/mjepa/tokenizers/{patches,numeric,bins,codebook,pipeline}.py`:
fixed 32-patch geometry (right, moneyness group, expiry group) over the
`[2,16,8,16]` surface with 128 numeric + 128 mask features per patch; typed
`TokenBatch` / `ContinuousTokenizer` with masked-zero values and strict shape
validation; train-only human quantile bins T1 (5 quantiles, searchsorted-right
ties, missing `-1`, diagnostics for frequencies/ties/coverage); and a
deterministic train-only MiniBatchKMeans T2 codebook (`k=64`, fixed seed,
balanced asset/session sampling, mask block weight 0.25, PAD=0/UNK=1,
code IDs >= 2, distance OOD threshold at 99th percentile). Manifests record
fit/train/feature/split hashes, usage, dead codes, entropy, distortion, mask
coverage and OOD diagnostics. Local token ID exports and audits are under
ignored `data/tokenizers/`; the exact numerical dataset remains unchanged.
PAD/UNK/codebook fitting is confined to training split patches; token novelty
is not alpha and no VQ-VAE/diffusion path is added.

```bash
python -m mjepa.cli tokenize fit --config configs/v1.json --fold D1 --synthetic --method kmeans
python -m mjepa.cli tokenize audit --config configs/v1.json --fold D1 --synthetic
pytest -q tests/unit/test_patches.py tests/unit/test_codebook.py
pytest -q
```

Entitlement gates are removed on the current research branch; synthetic fixture
fit/audit remains the default verified tokenizer path.

## M06 — JEPA core, same-capacity B3 and audit controls

M06 adds `src/mjepa/models/{batch,encoder,ema,collapse,heads,jepa,controls,trainer}.py`
and CLI commands `train jepa`, `train supervised`, `model audit`. The V1 model
keeps the exact fixed geometry: snapshot patch encoder 256→128→128 with
right/moneyness/expiry embeddings and masked mean pooling (missing-surface
embedding + availability flag), context projection 24→128, 273→128 fusion +
LayerNorm, past-only 2-layer temporal transformer with 4 heads/FFN 256 and lag
embeddings, horizon predictor, and a frozen EMA target snapshot encoder.
Training uses AdamW, 5% warmup/cosine schedule, gradient clipping, deterministic
resumable sampling/checkpoints, EMA after successful optimizer steps only, and
CPU-only smoke budgets. Typed `ContextBatch` and `FutureBatch` keep future
snapshots/targets separate from context forward; synthetic-only batches use
train-role fitting, no overnight targets and the sealed holdout F is never
loaded. `model audit` reports parameter counts, target freeze/EMA checks,
embedding collapse diagnostics (median std, effective rank, pairwise cosine),
and deterministic synthetic positive/null control outcomes. Synthetic smoke
results are mechanics checks only and do not qualify G2 or any real-data claim.

```bash
python -m mjepa.cli train jepa --config configs/v1.json --fold D1 --synthetic --steps 200 --device cpu
python -m mjepa.cli train supervised --config configs/v1.json --fold D1 --synthetic --steps 200 --device cpu
python -m mjepa.cli model audit --config configs/v1.json --fold D1 --synthetic
pytest -q tests/unit/test_jepa.py tests/unit/test_ema.py tests/unit/test_collapse.py tests/scientific/test_synthetic_controls.py
pytest -q
```

Artifacts are ignored under `artifacts/<fold>_jepa_synthetic/` and
`artifacts/<fold>_supervised_synthetic/` (checkpoints, head, train manifest,
audit report); no real data, cloud, GPU wheel or paid service is used
(`torch==2.16.0` CPU wheel pinned). Real-data training/audit paths require
entitlement gating, while canonical real-data schema gaps remain documented in ADR-002.

## M07 — preregistration, trial ledger and synthetic walk-forward rehearsal

M07 adds `src/mjepa/research/{preregistration,trials,cohort,holdout,walkforward,report}.py`:
dry-run only structured preregistration (H1/H3 primary sequential family,
H2 exploratory, fold/seeds/trial/cost/gate criteria, no approval or data
access), append-only local trial ledger with duplicate detection and trial
cap, exact-common-day paired cohort comparison preserving losing cases,
Holm/sequential gate helpers, sealed-holdout guards, a synthetic-only
walk-forward rehearsal report that records missing folds explicitly, and a
development report that refuses final/sealed scoring while F is locked.
Synthetic walk-forward reports remain **BLOCKED**
(`SYNTHETIC_REHEARSAL_INCOMPLETE`) and synthetic D1 evaluation is
`INCONCLUSIVE` (19 sessions < 60); D2/D3 synthetic folds are `NOT_MATERIALIZED`,
never invented. On `configs/real_research.json`, 497 XNYS sessions
(2024-01-02..2026-06-30; 374 dev + 123 post-F 2026 H1) were collected locally
with 2,911 final-pass requests (0 failures) under the raised 5,000-request cap;
sealed F (2025-07-01..2026-01-01) was not accessed. Independent review fixes
plus a v2 feature/model iteration added log-volatility persistence, IV term
slope/skew/IQR, per-asset calibrated ridge and HistGB quantile GBR. Corrected
runs have eval days D1 63, D2 59 (<60), D3 61, E4 122 and remain **INCONCLUSIVE
/ INCONCLUSIVE_INSUFFICIENT_DAYS** (`dev_gate_met=false`,
`scientific_pass=false`, primary passes 0/4): B2 ridge/GBR now beat B1
baselines in all folds, GBR is calibrated in all folds, but option increments
shrink with the stronger price-only baseline (ridge H1 +2.25%/+8.12%/+14.71%/
+9.09%; GBR H1 +0.21%/+3.12%/-1.02%/-0.89%) and H2 Greeks are unsupported;
D3/E4 ridge intervals remain uncalibrated (0.671–0.733); ADR-002 canonical gaps
remain. Frozen E5 confirmed the ridge calibration failure. A separate
pre-registered restricted JEPA vs matched B3 test on fresh E6 (2026 H2,
60 evaluation days) was **NOT_SUPPORTED**: JEPA loss 0.29309 vs B3 0.23227
(-26.19%, p=0.9989), JEPA encoder collapsed (rank 1.267); see
`research/JEPA-SERIOUS-TEST-RESULT.md`. Fold `F` remains sealed.

```bash
python -m mjepa.cli research preregister --config configs/v1.json --hypothesis H1-H3 --dry-run
python -m mjepa.cli synthetic generate --config configs/v1.json --sessions 160 --seed 42 --mode signal
python -m mjepa.cli research walkforward --config configs/v1.json --folds D1,D2,D3 --synthetic
python -m mjepa.cli research report --config configs/v1.json --stage development
python -m mjepa.cli research real-pilot --config configs/real_research.json --folds D1,D2,D3,E4
python -m mjepa.cli research walkforward --config configs/real_research.json --folds D1,D2,D3,E4
python -m mjepa.cli research report --config configs/real_research.json --stage development
python -m mjepa.cli research jepa-test --config configs/real_research_jepa.json --fold E6
pytest -q tests/scientific/test_holdout_guard.py tests/scientific/test_paired_cohort.py
pytest -q
```

Reports/ledger are written under ignored `artifacts/research/` and
`artifacts/real_research/`. Real restricted walk-forward reads the D1/D2/D3
fold reports; final/sealed report paths still require explicit operator-approved
F unlock, and no candidate/champion selection or F lookup occurs.
`scientific_pass` stays false pending independent review and ADR-002 resolution.

## M12 — bounded local research registry

M12 adds `src/mjepa/registry.py`: a local SQLite registry with versioned
migration, hypotheses/runs/artifacts/approvals/events/champion pointer and
history tables, strict experiment-manifest schema validation, duplicate
detection, append-only events, no self-approval by model/agent or proposer,
verified artifact checksums, atomic promotion/rollback, and retained rights-scope
metadata (entitlement gating is not enforced on the current research branch).
CLI adds `registry init`, `registry list` and plan-only
`research queue --dry-run`.

```bash
python -m mjepa.cli registry init --config configs/v1.json
python -m mjepa.cli registry list --config configs/v1.json
python -m mjepa.cli research queue --config configs/v1.json --dry-run
pytest -q tests/unit/test_registry.py tests/integration/test_promotion.py
pytest -q
```

The SQLite database lives under ignored `artifacts/registry/`. Completed
evidence is not edited; promotions require independent approval and valid
artifact checksums. Rights scope lineage is retained, while entitlement gating
is not enforced on the current research branch.

## M13 — read-only localhost API and offline Studio report

M13 adds `src/mjepa/api.py` and `src/mjepa/studio.py`: a read-only localhost
HTTP API with versioned health/models/forecast/forecast-batch/experiments
routes, contract validation, request IDs, sanitized errors, synthetic/real
record separation by API mode, batch limit 100, disabled decision endpoint,
localhost-only binding
and optional environment bearer token. Forecast artifacts are immutable JSON
files under ignored `artifacts/forecasts/`; no future actuals or restricted
payloads are served. `studio report` creates truthful offline Markdown/HTML
reports from aggregate artifacts only, explicitly marking synthetic data,
INCONCLUSIVE/BLOCKED statuses and missing artifacts, with no broker/order UI.

```bash
python -m mjepa.cli api check --config configs/v1.json --synthetic
python -m mjepa.cli studio report --config configs/v1.json --synthetic
pytest -q tests/integration/test_api.py tests/unit/test_forecast_contract.py
pytest -q
```

Reports/manifests are written under ignored `artifacts/reports/`. The API and
report never bypass registry approvals or sealed-holdout guards.

## M11 — optional decision adapter (local + mock-only, no live calls)

M11 adds `src/mjepa/decision/{base,local,jev,policy,evaluation}.py`:
typed `DecisionRequest`/`DecisionResult` with field allowlist, forbidden
raw/credential key rejection, byte/4096-token caps, state hash and result
validation; deterministic local quality/uncertainty comparator; mock-only
Jev adapter with fake transport, response validation, ≤2s timeout, ≤1 retry,
budget guard, circuit breaker after repeated failures and local error
provenance; hard-constraint filter independent of provider; optional
product-of-experts prior with `lambda=0` default preserving local support;
top-K recall helper. Live Jev calls are denied by default; only fake/mock
transports are implemented and no API key/network/credential is used. CLI
adds `decision check --provider local --synthetic` and
`decision check --provider jev --mock`.

```bash
python -m mjepa.cli decision check --config configs/v1.json --provider local --synthetic
python -m mjepa.cli decision check --config configs/v1.json --provider jev --mock
pytest -q tests/unit/test_decision.py tests/integration/test_jev_mock.py
pytest -q
```

G5 utility on authorized independent data remains unmeasured/blocked; provider
confidence is never treated as a calibrated market probability and cannot
override risk/forecast policy.

## M10 — synthetic-only economic replay, fills and cash ledger

M10 adds `src/mjepa/economic/{fills,ledger,replay,ffa}.py`: exact long-straddle
entry/exit debit/proceeds with configured multiplier, slippage and per-contract
fees (golden $3.00 case), conservative zero-proceeds unresolved exits, doubled
half-spread stress helper, chronological cash/position ledger with capital,
per-position/total-open/per-asset/max-position limits, duplicate/out-of-order
fill rejection and cash conservation; synthetic canonical-quote replay using
t+5m entry, t+30m scheduled exit, real bid/ask only, deterministic no-signal
and always-enter comparators plus train-only signal thresholds (calibration
void blocks signal), and local-only FFA fixture export with no orders/trade
endpoint. `economic report` produces aligned daily P&L comparisons and marks
status `INCONCLUSIVE`/`SYNTHETIC_MECHANICS_ONLY` (G4 not attempted; no real or
profitability claim).

```bash
python -m mjepa.cli economic replay --config configs/v1.json --fold D1 --synthetic
python -m mjepa.cli economic report --config configs/v1.json --fold D1 --synthetic
pytest -q tests/unit/test_fills.py tests/unit/test_ledger.py tests/scientific/test_economic_causality.py
pytest -q
```

Replay/report artifacts are under ignored `artifacts/<fold>_economic_synthetic/`.
Entitlement gates were removed on the current branch, but real-data economic
claims still require G0/canonical data evidence, a frozen champion and explicit
review; no orders are implemented.

## M14 — guarded mock/paper shadow replay and monitoring

M14 adds `src/mjepa/shadow.py`: local shadow state starts **STOPPED** with
orders/live service disabled; idempotent synthetic mock replay creates
immutable versioned forecasts and appends scores only when actual labels
mature/availability is reached, with no retroactive prediction changes;
monitoring detects rights cancellation, stale snapshots, data gaps,
model-version/rollback mismatch, OOD/abstain drift, coverage outside
0.70–0.90 and insufficient sessions (<30); safe stop records reasons. No
broker/order API, auto-retraining or live adaptation exists. CLI adds
`shadow replay --synthetic` and `shadow status`.

```bash
python -m mjepa.cli shadow replay --config configs/v1.json --synthetic
python -m mjepa.cli shadow status --config configs/v1.json
pytest -q tests/integration/test_shadow.py
pytest -q
```

State is under ignored `artifacts/shadow/state.json`. Real-data shadow replay
and live process start remain unimplemented/GateError-blocked in M14 mock-only
scope (no orders, process STOPPED); mock replay reports 19 synthetic sessions
(<30) as insufficient for any paper-shadow claim.

## M08 — asset profiles, state transitions and historical memory

M08 adds `src/mjepa/profiles.py` and `src/mjepa/memory.py`: frozen train-only
asset vocabulary with reserved UNKNOWN=0 and 10% identity dropout; deterministic
128-d frozen context embedding adapter; leave-one-asset-out diagnostic helper;
train-only KMeans k=8 state profiles with versioned fit hash and observational
conditional statistics (no invented personality labels); Laplace-smoothed
state transition matrix on adjacent same-session training contexts; and an
exact NumPy cosine historical memory index over matured training outcomes.
Queries enforce as-of availability, exclude future/unavailable/matured-later,
self/overlap records and unknown assets, and report explicit `unavailable`;
OOD distance uses the train 99th-percentile threshold and surprise is computed
only after actual maturity. No raw/licensed records are uploaded or exported.

```bash
python -m mjepa.cli profiles fit --config configs/v1.json --fold D1 --synthetic
python -m mjepa.cli memory build --config configs/v1.json --fold D1 --synthetic
python -m mjepa.cli memory query --config configs/v1.json --asset SYN_A --as-of 2025-01-06T16:00:00Z --synthetic
pytest -q tests/unit/test_memory.py tests/unit/test_profiles.py
pytest -q
```

Artifacts are under ignored `artifacts/D1_synthetic_profiles/` and
`artifacts/D1_synthetic_memory/`. Entitlement gates are removed on the current
branch, while canonical real-data inputs remain subject to ADR-002; G3
predictive/retrieval utility on an authorized new holdout is not claimed.

## M09 — synthetic residual scenario library and pricing checks

M09 adds `src/mjepa/world/{pricing,scenario}.py`: European reference
Black-Scholes parity/bounds/surface monotonicity/convexity checks, spread
bounds, train-only chronological out-of-fold residual path library
(12 five-minute steps: return, log-IV-change, log-spread-change), deterministic
whole-block scenario sampler with seed/path-immutability, positivity, TTE>0,
IV clip [.01,3] and clipping/rejection diagnostics, simulated-output labels,
and fixed-budget energy-score diagnostic against empirical unconditional
blocks. `world evaluate` is explicitly **INCONCLUSIVE /
SYNTHETIC_DIAGNOSTIC_ONLY**, `scientific_pass=false`,
`enabled_as_default=false`; no new held-out paired CI or real-data claim exists.

```bash
python -m mjepa.cli world fit --config configs/v1.json --fold D1 --synthetic
python -m mjepa.cli world simulate --config configs/v1.json --asset SYN_A --paths 1000 --seed 42 --synthetic
python -m mjepa.cli world evaluate --config configs/v1.json --fold D1 --synthetic
pytest -q tests/unit/test_scenario.py tests/unit/test_pricing.py
pytest -q
```

Library/paths/evaluation artifacts are under ignored
`artifacts/D1_synthetic_world/`. Scenario outputs are simulated, never actual
quotes/fills; real-data/conditional enablement requires new independent
validation and explicit approval.

## M15 — deliberate scale proposal (dry-run only; deferred)

M15 adds `src/mjepa/research/expansion.py` and `research propose --hypothesis
expansion --dry-run`: a structured single-expansion ADR checklist covering
minute data, more assets, higher Greeks, 0DTE, fundamentals/events/macro,
futures/crypto, full IV surface, larger encoder and discrete VQ-VAE, with
explicit requirements for positive untouched G2/G4 evidence, M12 registration,
rights/instrument conventions, new sealed windows, explicit budget/license and
operator approval. M15 remains **DEFERRED**: no data download, cloud/compute
expansion, provider call or model launch is authorized or implemented.

```bash
python -m mjepa.cli research propose --config configs/v1.json --hypothesis expansion --dry-run
python -m mjepa.cli providers probe --config configs/v1.json --dry-run
pytest -q
```

## ADR-001 — direct ThetaData SDK pilot engineering

`src/mjepa/providers/theta_sdk.py` provides an offline request planner and an
injected-client adapter for the SPY/QQQ/NVDA options pilot. It calls only the
SDK quote, first-order Greek, and open-interest methods at a 5-minute interval
where applicable. The adapter retains the request scope for lineage and checks
request hash plus request/byte/time quotas before returning raw in-memory rows;
entitlement gates are not enforced on the current branch. Returned rows are
**not canonical data**. The local collection script
`scripts/collect_theta_research.py` fetched 374 XNYS sessions for 2024-01-02 to
2025-06-30 into ignored `data/real_research_raw/` (2,173 final-pass requests,
0 failures; Greek bid/ask used for quote fields; 4 near-ATM strikes per expiry
for runtime, `strike_range=2`). The configured request cap was raised by the
operator to 5,000 with concurrency 5 for this local study. The SDK controls
response completion internally, so fixed in-flight time/memory cutoffs are not
guaranteed. Canonical mapping and G0 remain separate work: stock intraday OHLC
and second-order Greeks are not entitled under the current subscriptions and
provider publication timestamps are unavailable (see
`research/ADR-002-real-data-canonical-gaps.md`).

The later local archive contains 622 ETF sessions through 2026-12-28. A
read-only timing audit can be reproduced with:

```powershell
python -m mjepa.data.theta_timing_audit --raw-root data/real_research_raw
```

It verifies all OI file hashes and a monthly Greek sample, reporting counts
without market records. The audit finds pre-open 06:30 ET OI stamps but no
explicit Greek publication/availability column or local ETF OHLCV. These
structural observations do not establish canonical G0; see ADR-002 and the
negative E5/E6 study records.
