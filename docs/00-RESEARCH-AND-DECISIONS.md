# Research assessment and design decisions
Version 1.0 — proposed, not validated. Sources are catalogued in 15-SOURCES.md. External repository code and licenses were assessed from published documentation/repository pages; no upstream repository was cloned, benchmarked, or audited file-by-file.

## What we actually know
- I-JEPA learns predictive representations with masked inputs and an encoder/predictor/target-encoder design [R01]. V-JEPA 2 extends predictive video representations to physical dynamics and planning [R02]. That is evidence for a methodology, not for financial forecasting. Market time is irregular, nonstationary, subject to jumps, and usually not controlled by a retail trader.
- TS-JEPA specifically applies joint embeddings to time series [R03]; its public repo is a closer starting reference than video pretraining. Its reported benchmarks are not options-market alpha. License was not established from the retrieved repository page; treat code as reference only until license verified.
- Kronos trains a financial OHLCV/K-line tokenizer and autoregressive model [R04]. It is a useful price-only comparison, not a Greek-surface model. Chronos uses scaled and quantized time-series values [R05]; compare zero-shot or retrained models with point-in-time controls. No credit for a pretrained model whose training corpus may overlap a frozen test window.
- VICReg offers variance/covariance regularizers to combat collapse [R06]. EMA alone is not a proof of non-collapse; diagnose variance, effective rank, predictor skill and useful probes.
- Jev is a hosted typed assessment API, not an openly verified market predictor; Jev-JEPA is a preprint on planning priors [R07/R08]. Use decisions as optional search priors, not forecast probabilities. Do not assume MJEPA inputs can be uploaded.
- Options quote/Greek values often encode the same information (spot, strike, time, IV, pricing convention). Their inclusion can be valuable inductive bias but cannot create new information mechanically. A signed dealer-GEX series requires position/inventory assumptions; chain OI alone is unsigned and delayed.
- Evaluation of strategy configurations is susceptible to repeated-search overfitting [R09]. Latent prediction loss is not enough; exact forecast targets, paired baselines, dependence-aware confidence intervals and transaction costs matter.

## Proposed research hypotheses (pre-register before data inspection)
| ID | Hypothesis | Contrast | Primary outcome | Falsification |
|---|---|---|---|---|
| H1 | Options add predictive information | price/volume vs same model plus quotes/IV | 30m log realized variance quantile loss | no reliable improvement vs controls |
| H2 | Greeks add representation value over price/IV | matched same model, raw quotes/IV vs + Greeks | same | no improvement after feature/budget match |
| H3 | JEPA pretraining helps | matched architecture trained supervised from scratch vs frozen/fine-tuned JEPA | same | fails G2 or collapse |
| H4 | Discrete vocabulary helps | continuous vs continuous + clustered IDs vs bins, matched inputs | same; retrieval as secondary | no predictive/retrieval utility or quantization loss |
| H5 | Asset embeddings and peers help | shared vs identity and point-in-time peer features | same, plus leave-one-asset-out | gain concentrated in one symbol only |
| H6 | Scenario model represents joint futures | block empirical residual vs predictive paths | calibration, energy score, tail coverage | implausible prices/arbitrage or no score gain |
| H7 | MJEPA produces economic value | same controlled rules using baseline vs champion | net daily P&L, paired block CI | nonpositive/uncertain net edge after costs |
| H8 | Jev increases research search utility | identical compute/time budget, local heuristic/classifier vs Jev | top-K discovery recall and net utility | no improvement or rights blocked |

All hypotheses can fail. H1/H3 are primary decision gates; H2/H4 exploratory but retain Greek and discrete representations for interpretable research where useful. H5–H8 conditional. Pretrained generic models are diagnostics unless training-cutoff provenance is documented.

## Open-source / reusable technology matrix
| Candidate | Use | Reuse decision | License/status |
|---|---|---|---|
| [TS-JEPA](https://github.com/Sennadir/TS_JEPA) | temporal masking, comparison | inspect design, independently implement minimal temporal model; optional benchmark after license check | paper public, code license unverified |
| [Meta V-JEPA 2](https://github.com/facebookresearch/vjepa2) | EMA, encoder/predictor abstractions, masking | reference algorithms; maybe selective reuse with attribution; no video patch/weights or robotics control | repo lists MIT majority and Apache-2.0 portions; verify file/weight-specific terms at pinned commit |
| [I-JEPA](https://github.com/facebookresearch/ijepa) | latent masked prediction | research reference, archived repository, avoid dependency | verify exact file licenses if copying |
| [Kronos](https://github.com/shiyu-coder/Kronos) | discrete OHLCV tokenizer and financial baseline | optional isolated adapter, benchmark price-only on authorized data | repo LICENSE MIT; model weights/dataset separate review |
| [Chronos](https://github.com/amazon-science/chronos-forecasting) | probabilistic forecasting baseline | optional adapter; compare aligned target/frequency; no feature parity claims | check pinned code and weight/model card licenses |
| [QuantLib](https://www.quantlib.org/) | validated option pricing and day counts | use for American/European reference and later exact repricing; pin tested bindings | modified BSD [R13] |
| [PyTorch](https://pytorch.org/) | neural nets | primary framework, CPU-compatible modules | upstream license check/pin wheel |
| [DuckDB](https://duckdb.org/), [Polars](https://pola.rs/), [Arrow](https://arrow.apache.org/) | data pipeline and Parquet | primary reusable engines; choose Polars transforms and DuckDB audit queries | verify pinned licenses |
| [scikit-learn](https://scikit-learn.org/) | ridge, gradient boosting, KMeans, calibration | baseline and tokenizer; local classifiers | verify pinned license |
| [pandas-market-calendars](https://github.com/rsheftel/pandas_market_calendars) or [exchange_calendars](https://github.com/gerrymanoim/exchange_calendars) | sessions, shortened holidays | pick one authoritative calendar adapter plus fixture tests | verify supported instrument schedule and license |
| [MLflow](https://mlflow.org/) | tracking | defer; SQLite+JSON local registry enough | optional |
| [FastAPI](https://fastapi.tiangolo.com/) | versioned service | optional after forecast validity; no trading endpoint | verify pinned license |

No massive fork, no transformer training from video, no vector DB requirement, no RAG of licensed records to external AI. At M00 create SBOM (package, source URL, version/commit, SPDX license, notices, weight/data restrictions). Pin versions only after actual install test and confirm licenses; do not force arbitrary latest GPU wheels. Alternatives may be proposed via ADR but compare on same data and budget.

## Major challenges to original assumptions
1. Predictable latent space can hide crucial tails: require direct numeric probes, calibration, tail metrics. Deterministic MSE latent model may learn conditional means; not a probabilistic simulator.
2. Tokenizing every number as text inflates context. Use fixed-grid masked numerical patch tokens, then independently test discrete codebooks. Retain exact quote records separately (subject to rights). Discrete Greek tokens are a testable interface, not mandatory for predictions.
3. Whole-chain compression loses strike-specific executable quotes. Keep exact contract-level data and use grid only for learning. No imaginary quote from a grid bin in P&L.
4. Cross-sectional correlated samples and overlapping windows inflate apparent sample size. Split across ALL symbols by calendar; bootstrap by whole day across symbols. Time windows and labels may never cross split boundaries or sessions.
5. Avoid full-market ingestion until an entitlement/license pilot measures cost. Individual feed subscriptions, stock vs options, and specific dates/endpoints must be verified; rights for derivative artifacts and off-premise training are uncertain.
6. Don't infer profit from calibrated volatility forecasts. Compare same predefined options strategy on withheld data, bid/ask fills, commissions and failure cases; no live orders.
7. Asset-specific profiles should be learned and regularized; one hot symbol may dominate. Use equal-asset weighting and unknown asset mode.
8. Optional Jev is not directly consuming latent vectors as native JEPA states. Use authorized summaries only, calibrate locally, cannot override risk; source-controlled local baseline first.

## Status of architecture decisions
Established: point-in-time handling, chronological validation, holdout isolation, preserved contract identity, proper scoring rules, baseline comparison, no live orders. Proposed experimental: JEPA, Greek channel separation, optional tokens, per-asset embeddings, probabilistic paths. Conditional: extensive feeds, autonomous loop, Jev, Studio, cloud training, commercial redistribution. Operator has not accepted provisional thresholds or paid spend; verify at M00. No research outcome is asserted.
