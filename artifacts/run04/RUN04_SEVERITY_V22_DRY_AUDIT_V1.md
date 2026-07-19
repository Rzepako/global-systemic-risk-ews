# Run04 Severity V22 Dry Audit V1

Final status: `READY_FOR_SEVERITY_SCORE_ONCE_AUTHORIZATION`

No model was fitted and no severity holdout score was produced.

## Checks

- PASS: input hash: recovered_builder
- PASS: input hash: accepted_severity_lock
- PASS: input hash: binary_protocol
- PASS: input hash: binary_evaluation_lock
- PASS: input hash: snapshot_a_monthly_scores
- PASS: input hash: snapshot_b_monthly_scores
- PASS: input hash: feature_panel
- PASS: input hash: target_policy
- PASS: input hash: event_registry
- PASS: accepted severity identity
- PASS: SNAPSHOT_A constructible without fitting
- PASS: SNAPSHOT_A holdout event labels excluded from fit
- PASS: SNAPSHOT_B constructible without fitting
- PASS: SNAPSHOT_B holdout event labels excluded from fit
- PASS: predictive feature denylist
- PASS: fixed threshold and no tournament
- PASS: future output schema locked

## Future command

`python run04_severity_v22_exact_runner_v1.py --mode execute-score-once --authorization "AKCEPTUJE RUN04 SEVERITY V22 SCORE-ONCE V1"`
