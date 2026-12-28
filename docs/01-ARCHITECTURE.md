# Architecture and domain boundaries (normative)

## The minimal vertical slice
A sealed historical snapshot stream -> canonical Arrow/Parquet -> causal feature surface -> model & calibrated heads -> versioned forecast artifact -> historical economic test. No LLM needed. MJEPA independently exposes forecasts to FishingForAlphas (FFA). FFA owns strategy construction, optimization, portfolio risk and execution; MJEPA may have a minimal research-only simulator to test forecast utility reproducibly. No broker keys or live order endpoints.

```mermaid
flowchart TD
 A[Licensed feed or synthetic generator] --> B[Canonical immutable partitions]
 B --> C[As-of snapshots and quality audit]
 C --> D[Contract table and masked surfaces]
 D --> E[Train-only scalers and optional discrete codebooks]
 E --> F[Price/IV and Greek representations]
 F --> G[Baselines and JEPA context encoder]
 G --> H[Latent future predictor]
 H --> I[Numeric forecast heads and calibration]
 I --> J[Forecast registry / local API]
 J --> K[FFA research consumer]
 I --> L[Historical quote replay]
 G --> M[Embedding memory / regime research]
 I --> N[Optional joint path simulator]
 J --> O[Optional decision provider]
```

## Boundaries
| Module | Owned types | No responsibility |
|---|---|---|
| providers | Entitlements, capabilities, RawBatch | model training |
| canon | Instrument, OptionQuote, Trade, Bar, Interest, Greek | future-derived features |
| features | SnapshotKey, Surface, FeatureSpec | order submission |
| splits | SplitManifest, SampleKey | scoring/optimizing |
| tokenizers | Normalizer, Codebook, PatchEncoder | price execution |
| models | ContextEncoder, TargetEncoder, Predictor, Head | data download |
| evaluation | ForecastRecord, TargetRecord, MetricBundle | live trade decisions |
| memory | NeighborRecord, StateProfile | dealer identity inference |
| world | ScenarioPath, ScenarioDiagnostics | changing actual market with trades |
| economic | Fill, Position, PnL, ledger | order submission |
| decision | DecisionRequest/Result, Providers | overriding risk rules |
| registry | RunManifest, rights/lineage, approval | autonomous promotion |
| api | immutable forecast reads, batch job status | raw restricted data export |

## Repository target layout
```text
src/mjepa/
  cli.py               # argparse or Typer, one CLI
  config.py, types.py, exceptions.py
  providers/{base,synthetic,theta_v3}.py
  data/{schemas,store,calendar,asof,audit,splits}.py
  features/{greeks,surface,context,normalization,labels}.py
  tokenizers/{numeric,bins,codebook,patches}.py
  models/{baselines,encoder,jepa,heads,train,calibrate}.py
  evaluation/{metrics,bootstrap,walkforward,report}.py
  profiles/, memory/, world/, economic/, decision/, registry/, api/
tests/{unit,integration,scientific,fixtures}/
configs/, docs/, implementation/, contracts/, templates/, scripts/
research/               # non-proprietary preregistration; status
artifacts/, data/       # ignored and rights-controlled; not vendored
pyproject.toml, lockfile, .github/workflows/ci.yml
```
Use dataclasses / Pydantic or typed protocols at boundaries; pure numpy/pytorch for numerical kernels, Arrow schema in data layer. Avoid circular imports: data -> features -> models -> evaluation -> registry/API, decision/economic consume forecasts. All methods operate offline by default; network providers explicit. API later should serve approved immutable forecast records and metadata, not expose live model mutation.

## Runtime and safety
CPU required. Single-process trainer default, optional GPU selection, no import-time downloads. Version all format/contracts. Validate config strictly; reject unknown keys and NaN. Use content-addressed manifests; file writes atomic temp+rename; partition manifest and checksums provide recovery. Never overwrite frozen data/version. Structured logs with no feed payloads. Rights policy checked on load, save, export, cloud and decision calls (see 02).
