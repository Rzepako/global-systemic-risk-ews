# Run04 Materialization Training-Side Signature Prep Protocol Lock V1

Status: `LOCKED_AWAITING_TRAINING_SIDE_SIGNATURE_PREP_AUTHORIZATION`

## Scope

This runner may create training-side contribution evidence and robust event signatures only. It cannot compare holdout events with prototypes and cannot emit materialization predictions.

## Frozen evidence path

For each snapshot, the runner loads its frozen binary joblib and applies the stored design medians, imputer, scaler, coefficients and training empirical CDF to Nordic, Tequila and Asia H24 pre-onset months. No model or preprocessor is fitted.

The fixed binary threshold is 0.675. Only training-side months meeting that frozen signal threshold enter signatures. For every standardized interaction and coefficient-by-value contribution, the runner exports median, q25, q75, IQR and last-minus-median.

## Prototype contract

- Nordic 1990: `INSTITUTIONAL_BALANCE_LED`
- Tequila 1994: `MARKET_LED`
- Asia 1997: `MARKET_LED`

GFC, Euro Debt and 2023 Bank Stress are excluded from both snapshots. GFC is not borrowed by Snapshot B.

Event identifiers and materialization classes are metadata for grouping and prototype membership, never predictive signature fields. Historical Run03 OOF signatures, severity fields, transmission labels and `primary_transmission_channel` are prohibited.

## Execution barrier

Dry-run verifies hashes, dimensions, finite transformations, signal-month availability and class accounting. Authorized execution creates only the five locked training-side evidence files. A separate future protocol is required before any holdout materialization classification.

