# Data permission checkpoint — M01 (not approval)

- Operator: operator states local storage is permitted while membership is active and points to existing ThetaData-derived files in `C:\Work\Trading\Data`. The account-specific vendor text has not been supplied to this repository.
- Provider / product / actual agreement version: ThetaData / Theta Terminal v3 (public docs reviewed; actual signed terms/version not verified).
- Account entitlement verified: no — options entitlement does not prove stock/index entitlement; terminal not queried.
- Permission evidence / written response reference: none on file.
- Expiration / cancellation / termination deletion deadlines: unknown; written clarification required.
- Scope ID: `theta_v3-unapproved` (see `configs/data_rights.json`; status `BLOCKED_REAL_DATA`).
- Local raw history storage permitted? Operator attests yes while membership is active; account-specific terms and termination date are not recorded here. Existing files are in `C:\Work\Trading\Data` and the ignored local probe directory.
- Transformed features / labels permitted? [unknown / denied by default]
- Training / trained weights / token codes / embedding memory permitted? [unknown / denied by default]
- Retaining derived artifacts after cancellation permitted? [unknown / denied by default]
- Cloud processing / transfer / backups permitted? [unknown / denied by default]
- External Jev/LLM summaries permitted? [unknown / denied by default]
- Redistribution / API integration / commercial licensing permitted? [unknown / denied by default]
- Approved storage destinations / recipients: none for real data.
- Prohibited operations: all real-data ingestion, persistent storage, derived artifact retention, cloud transfer, external transfer, export/redistribution until written approval.
- Deletion/certification procedure and reviewer: deletion dry-run helper only; no automated destructive deletion; operator must confirm and apply after approval.
- Approved by / time: not approved.
- Status: BLOCKED_REAL_DATA

Suggested vendor questions: Please confirm in writing whether my personal subscription permits storing historical quotes/Greeks locally for research, transforming them into research feature tables, training neural models, retaining learned weights/embeddings during and after subscription termination, using third-party compute with no redistribution, sending derived summaries to an external AI API, and consuming forecasts privately via another local application. Please specify usage/retention, derivative attribution/deletion, commercial terms, and applicable exchange terms. Do not send credentials with the question.

M01 synthetic/mock path only: `providers capabilities --provider synthetic` and
`providers probe --provider theta_v3 --dry-run` work without real data; `--execute`
requires an explicit approval reference, `limits.allow_real_data=true` and an
approved, unexpired rights manifest with the required permission flags.
