# Run04 Materialization Prototype-Cosine Protocol Lock V1

Status: `LOCKED_AWAITING_MATERIALIZATION_SCORE_ONCE_AUTHORIZATION`

## Identity

The fixed head is `event_signature_prototype_cosine`. Allowed outputs are `MARKET_LED` and `INSTITUTIONAL_BALANCE_LED`; `INSTITUTIONAL_BALANCE_SHEET_LED` is forbidden.

## Prototype lock

For each snapshot separately, the market centroid is the arithmetic mean of Tequila and Asia signatures. The institutional centroid is the Nordic signature. GFC, Euro Debt and 2023 Bank Stress never enter prototype construction. GFC is not borrowed by Snapshot B.

## Holdout signatures

Each evaluated event uses its H24 pre-onset feature panel, the corresponding frozen snapshot design, stored imputer/scaler, frozen coefficients, stored training empirical CDF and binary threshold 0.675. Only frozen signal months enter median, q25, q75, IQR and last-minus-median statistics.

An event with zero signal months receives `MATERIALIZATION_NOT_EVALUABLE_NO_SIGNAL_SIGNATURE`; no class is forced.

Cosine comparison is restricted to finite columns belonging to the same snapshot-specific signature space. Columns from the other snapshot are never imputed or compared.

## Leakage guards

Event identifiers and onsets are grouping metadata only. Holdout materialization labels, historical Run03 OOF signatures, severity class, transmission labels and `primary_transmission_channel` are absent from predictive vectors. No tuning, refitting or threshold selection is permitted.

Dry-run verifies constructibility only and cannot emit final materialization predictions.

