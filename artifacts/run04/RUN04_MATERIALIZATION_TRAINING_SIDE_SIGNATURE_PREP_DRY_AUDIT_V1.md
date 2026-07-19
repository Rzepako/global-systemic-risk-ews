# Run04 Materialization Training-Side Signature Prep Dry Audit V1

Final status: `READY_FOR_TRAINING_SIDE_SIGNATURE_PREP_AUTHORIZATION`

No signature prep or holdout materialization prediction was executed.

## Checks

- PASS: input hash: snapshot_a_model
- PASS: input hash: snapshot_b_model
- PASS: input hash: feature_panel
- PASS: input hash: target_policy
- PASS: input hash: event_registry
- PASS: input hash: binary_protocol
- PASS: input hash: binary_evaluation
- PASS: input hash: severity_score_once
- PASS: input hash: transmission_score_once
- PASS: input hash: recovered_materialization_builder
- PASS: input hash: training_side_audit
- PASS: SNAPSHOT_A fitted preprocessing present
- PASS: SNAPSHOT_A/EVT_GLB_1990_NORDIC_BANKING locked design dimensions
- PASS: SNAPSHOT_A/EVT_GLB_1990_NORDIC_BANKING standardized cells finite
- PASS: SNAPSHOT_A/EVT_GLB_1990_NORDIC_BANKING contributions finite
- PASS: SNAPSHOT_A/EVT_GLB_1990_NORDIC_BANKING frozen binary signal months available
- PASS: SNAPSHOT_A/EVT_GLB_1994_TEQUILA locked design dimensions
- PASS: SNAPSHOT_A/EVT_GLB_1994_TEQUILA standardized cells finite
- PASS: SNAPSHOT_A/EVT_GLB_1994_TEQUILA contributions finite
- PASS: SNAPSHOT_A/EVT_GLB_1994_TEQUILA frozen binary signal months available
- PASS: SNAPSHOT_A/EVT_GLB_1997_ASIAN locked design dimensions
- PASS: SNAPSHOT_A/EVT_GLB_1997_ASIAN standardized cells finite
- PASS: SNAPSHOT_A/EVT_GLB_1997_ASIAN contributions finite
- PASS: SNAPSHOT_A/EVT_GLB_1997_ASIAN frozen binary signal months available
- PASS: SNAPSHOT_B fitted preprocessing present
- PASS: SNAPSHOT_B/EVT_GLB_1990_NORDIC_BANKING locked design dimensions
- PASS: SNAPSHOT_B/EVT_GLB_1990_NORDIC_BANKING standardized cells finite
- PASS: SNAPSHOT_B/EVT_GLB_1990_NORDIC_BANKING contributions finite
- PASS: SNAPSHOT_B/EVT_GLB_1990_NORDIC_BANKING frozen binary signal months available
- PASS: SNAPSHOT_B/EVT_GLB_1994_TEQUILA locked design dimensions
- PASS: SNAPSHOT_B/EVT_GLB_1994_TEQUILA standardized cells finite
- PASS: SNAPSHOT_B/EVT_GLB_1994_TEQUILA contributions finite
- PASS: SNAPSHOT_B/EVT_GLB_1994_TEQUILA frozen binary signal months available
- PASS: SNAPSHOT_B/EVT_GLB_1997_ASIAN locked design dimensions
- PASS: SNAPSHOT_B/EVT_GLB_1997_ASIAN standardized cells finite
- PASS: SNAPSHOT_B/EVT_GLB_1997_ASIAN contributions finite
- PASS: SNAPSHOT_B/EVT_GLB_1997_ASIAN frozen binary signal months available
- PASS: both accepted prototype classes represented
- PASS: prototype event allowlist exact
- PASS: historical OOF signatures disabled
- PASS: forbidden predictive inputs absent
- PASS: runner scope excludes holdout predictions

## Future command

`python run04_materialization_training_side_signature_prep_runner_v1.py --mode execute-signature-prep --authorization "AKCEPTUJE RUN04 TRAINING SIDE SIGNATURE PREP V1"`
