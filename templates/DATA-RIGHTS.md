# Data permission checkpoint — operator-attested local scope

- Operator: operator confirms local storage, derived features and training are permitted while membership is active and points to existing ThetaData-derived files in `C:\Work\Trading\Data`. Recorded in `configs/data_rights_operator.json`; account-specific agreement text has not been supplied.
- Provider / product / actual agreement version: ThetaData / Theta Terminal v3 (public docs reviewed; actual signed terms/version not verified).
- Account entitlement verified: options quote/Greek/OI access observed in the bounded local probe; stock intraday OHLC was denied. Index entitlement is not established by that probe.
- Permission evidence / written response reference: operator chat attestation on 2026-12-28; no vendor response or account-specific agreement text on file.
- Expiration / cancellation / termination deletion deadlines: permission lasts only while membership is active per operator; exact membership end date is not recorded. Scope review date is 2026-12-31.
- Scope ID: `theta_v3-operator-authorized-local-2026-12-28` (see `configs/data_rights_operator.json`; synthetic default remains in `configs/data_rights.json`).
- Local raw history storage permitted? Operator attests yes while membership is active; account-specific terms and termination date are not recorded here. Existing files are in `C:\Work\Trading\Data` and the ignored local probe directory.
- Transformed features / labels permitted? Operator attests yes while membership is active.
- Training / trained weights / token codes / embedding memory permitted? Operator attests yes while membership is active.
- Retaining derived artifacts after cancellation permitted? No permission attested; stop use on membership lapse and review deletion obligations.
- Cloud processing / transfer / backups permitted? No.
- External Jev/LLM summaries permitted? No.
- Redistribution / API integration / commercial licensing permitted? No external redistribution; local private consumption only.
- Approved storage destinations / recipients: `C:\Work\Trading\Data` and ignored `C:\Work\Trading\mjepa\data\real_pilot_probe`; operator only.
- Prohibited operations: cloud transfer, external transfer, export/redistribution and orders. New live provider requests require a separate bounded execution approval; existing local data may be used within the operator-attested scope.
- Deletion/certification procedure and reviewer: deletion dry-run helper only; no automated destructive deletion; operator must confirm and apply after approval.
- Approved by / time: operator attestation, 2026-12-28; review by 2026-12-31 while membership remains active.
- Status: APPROVED for local storage, derived features and training in the operator scope; synthetic default configuration remains unchanged.

Open recordkeeping detail: retain the account-specific agreement/version if available and determine the deletion obligation when membership ends. No permission for post-membership retention is claimed.

Current branch status: entitlement/rights gates are not enforced in the
provider, registry, API or research report paths. `configs/v1.json` remains
the synthetic default; `configs/real_research.json` is the explicit local
research profile (`mode=real_research`, `provider=theta_sdk`,
`limits.allow_real_data=true`). The operator attestation remains recorded in
`configs/data_rights_operator.json` for lineage/audit, and cloud, external
transfer, export, orders and sealed-holdout unlock remain prohibited.
