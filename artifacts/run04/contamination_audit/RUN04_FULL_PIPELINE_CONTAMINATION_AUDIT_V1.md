# Run04 Full Pipeline Contamination Audit V1

## Final decision

Full pipeline status: `PIPELINE_CLEAN_NO_OOF_DATA_CONTAMINATION`.

All five final output locks are present and every asserted final artifact hash matches. No model was trained, no threshold was selected and no prediction was regenerated during this audit.

## Layer statuses

| Layer | Status |
|---|---|
| Binary watch | `CLEAN_NO_OOF_DATA_CONTAMINATION` |
| Severity alert | `CLEAN_NO_OOF_DATA_CONTAMINATION` |
| Transmission attribution | `CLEAN_NO_OOF_DATA_CONTAMINATION` |
| Training-side materialization prototypes | `CLEAN_NO_OOF_DATA_CONTAMINATION` |
| Materialization prototype-cosine | `CLEAN_NO_OOF_DATA_CONTAMINATION` |
| Cross-layer order | `CLEAN_NO_OOF_DATA_CONTAMINATION` |

## OOF boundary

Run03 OOF supplied development history: selected architecture, model and feature families, thresholds, policy names and deterministic builder logic. These are allowed frozen design choices. Recovered source code is used as logic, not as predictive data.

One selected OOF CSV is referenced by the binary runner's **dry-audit-only** identity check. It is classified as `OOF_DERIVED_DATA`, but it is not on the `execute-score-once` call path: `execute-score-once` does not call `dry_checks`, and no OOF value enters fitting, preprocessing, empirical CDF construction, scoring or evaluation. This documented metadata-only use does not contaminate the holdout result.

## Binary watch

The score-once execution rebuilt Snapshot A and B from the canonical feature panel and frozen target contract. Each fit interval ends before its evaluated events. Feature selection, imputation, scaling, elastic-net fit and training empirical CDF are snapshot-local and pre-holdout. Threshold 0.675 and cap policy were protocol-locked before scoring. No Run03 monthly OOF score is an execution input and no post-score policy change is present.

## Severity alert

Severity uses the fixed `pca_short_h_v22 / min_signal_h12_cap075_age0_p1` identity and threshold 0.700. It is freshly reconstructed from the Run04 binary signals, canonical panel and permitted pre-holdout training labels. It does not use the earlier date-matched diagnostic overlay or any Run03 OOF severity score/class. Evaluated-event labels are excluded from severity fitting and selection.

## Transmission attribution

Transmission is not a supervised endpoint. It multiplies standardized locked feature values by locked binary coefficients. Run03 transmission labels and contribution rows are absent. `primary_transmission_channel` is an output; `severity_class`, event/outcome fields and transmission labels are not attribution inputs.

## Training-side prototypes

Prototype signatures are reconstructed separately in each frozen Snapshot A/B model space. Only Nordic 1990, Tequila 1994 and Asia 1997 are sources. GFC, Euro Debt and 2023 are excluded. Event IDs and class labels provide grouping/prototype membership metadata and are removed from signature vectors. No Run03 OOF signature is substituted. The institutional class has one source event (Nordic), which materially limits taxonomy validation.

## Materialization

Holdout signatures use the matching snapshot design and frozen signal rule. Class centroids use only the training-side Run04 signatures. No evaluated event supplies its own class label, and final outputs contain only `MARKET_LED` or `INSTITUTIONAL_BALANCE_LED`; forbidden `INSTITUTIONAL_BALANCE_SHEET_LED` is absent. Classification uses cosine similarity only. No correctness label is present in the final result, so no pre-prediction or post-hoc correctness join affects the model.

## Pipeline order

Operational order is binary watch -> severity alert -> transmission attribution -> training-side prototype prep -> materialization classification. The data graph deliberately branches from the locked binary model: materialization reconstructs numeric contribution/signature evidence and does not consume transmission labels or `severity_class`. No materialization output feeds transmission, severity or binary, and no holdout correctness field changes an upstream choice.

## Provenance ceiling

The recovered builders match the frozen methods and output contracts, but methodological/source matching is not equivalent to byte-for-byte proof of the historical source executed during Run03. This limits historical provenance claims, not Run04 contamination status. Detailed claim ceilings are recorded in `run04_full_pipeline_claim_ceiling_v1.csv`.

## Thesis-ready interpretation

Run04 used OOF only as architecture and model-selection history and as a source of fixed executable logic. All evaluated Run04 outputs were generated anew in chronological, snapshot-specific model spaces, without using OOF-derived predictions, severity states, attribution rows, event signatures or materialization predictions as execution inputs. Holdout event labels did not build prototypes or alter upstream choices; consequently, the pipeline is clean of OOF data contamination, while its claims remain those of an external-style chronological audit rather than untouched independent external validation.
