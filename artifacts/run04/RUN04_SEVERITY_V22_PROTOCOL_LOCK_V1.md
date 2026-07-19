# Run04 Severity V22 Protocol Lock V1

Status: `LOCKED_AWAITING_SEVERITY_SCORE_ONCE_AUTHORIZATION`

This protocol reconstructs only the accepted severity identity `pca_short_h_v22 / min_signal_h12_cap075_age0_p1` at fixed threshold `0.700`. It consumes the unchanged Run04 binary score-once signals; it does not refit or rescore binary.

## Chronology

Snapshot A fits severity components only through 2003-07 and scores from 2005-08. Snapshot B fits only through 2007-07 and scores from 2007-08. H12 labels and H24 signal-manifold membership are permitted only inside each pre-holdout fit interval. Holdout event labels cannot enter fitting, preprocessing, empirical CDF construction, policy selection or thresholding.

## Exact severity construction

The H12 component uses the accepted sparse elastic-net design with training-local top-pairs k=4, median imputation, StandardScaler and training empirical CDF. The PCA component is fitted on pre-holdout H24-positive training observations and transformed against pre-holdout reconstruction errors. The locked score is `min(pca_signal_anomaly, short_h12_risk)`. Alert requires the already frozen binary signal and severity score at least 0.700.

The historical alert cap 0.075 is retained as policy metadata and an evaluation guard, not as a post-score mechanism for deleting alerts. No threshold or candidate selection is permitted.

## Execution barrier

Dry audit may inspect hashes, schemas and class accounting but must not fit PCA/logit or create severity scores. Score-once requires the separate authorization token embedded in the lock. Existing binary outputs remain immutable.

