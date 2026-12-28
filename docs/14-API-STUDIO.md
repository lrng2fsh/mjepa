# MJEPA integration API and research Studio (conditional)

Do not build a trading terminal before establishing predictive value. Initial interface CLI output JSON/Parquet and simple offline report; opt-in API after M07. FFA can consume forecasts without any MJEPA source dependency. Local FastAPI, versioned OpenAPI, auth token in environment if nonlocal later (nonlocal disabled until rights review). All responses contain schema_version and request ID.

| Method | Route | Behavior |
|---|---|---|
| GET | /v1/health | readiness, registry model ID, data status/rights (no credentials) |
| GET | /v1/models | approved model metadata and coverage |
| GET | /v1/forecasts?asset_id=&as_of=&horizon_steps=&model_id= | exact immutable result or 404; if model not ready 503; no future records |
| POST | /v1/forecast-batch | local authorized historical as-of queries, max 100 records, idempotency key; optional after basic GET |
| GET | /v1/profiles/{asset_id} | authorized aggregate asset profile, versioned |
| GET | /v1/experiments/{run_id} | sanitized metadata and metrics, no feed records |
| POST | /v1/neighbors | optional authorized IDs/summary, no raw data export |
| POST | /v1/decisions | optional typed decision endpoint, disabled default |

Forecast schema contracts/forecast.schema.json. UTC ISO timestamps; price returns decimal, RV target log decimal variance, IV decimal; client displays properly. Null predictions must have explicit abstain flag/reasons. Versioning: minor additive, breaking change new v2 route, reject unknown incompatible schema. Content hash exact output, latest snapshot selection <= requested as_of only with explicit latest flag and return cutoff; never backdate. Read-only FFA adapter parse/validate, no auth bypass; API 403 if rights denied. Health no marketing score. Errors {schema_version,request_id,code,message} sanitized; 400 invalid input,404 absent,409 model version mismatch,422 invalid schema,429 rate limit,503 not ready. No live broker actions. Batch deterministic and bounded.
 
## Studio scope
After research gate, build minimal local UI or static report first. Sections: asset/snapshot quality and surface heatmaps (moneyness x expiry, right and channel selectors, missing cells gray, units/time labels); forecast vs observed matured labels, intervals and calibration; transition table and historical neighbors; experiment comparison paired metrics across folds, baseline vs champion and confidence intervals; compute costs and research status/negative results. Distinguish synthetic vs real data, simulated vs realized, predictions vs actual and unknown. Filter model version, symbol, as-of, horizon; no made-up percentages. No decorative metrics or execution actions. UI framework optional (React/TS if chosen), no proprietary interface clone. Use artifact-backed data APIs, rights gating, no external analytics. Accessibility: keyboard, contrast, labels; surface heatmap include legend and masks, table alternative. Tests API contract and invalid/missing data, UI no future actuals before availability, no raw restricted payload. Deliver CLI and report first; UI may be deferred completely.
