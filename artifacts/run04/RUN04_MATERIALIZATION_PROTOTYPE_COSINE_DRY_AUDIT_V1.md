# Run04 Materialization Prototype-Cosine Dry Audit V1

Final status: `READY_FOR_MATERIALIZATION_PROTOTYPE_COSINE_SCORE_ONCE_AUTHORIZATION`

No holdout materialization prediction was executed.

## Checks

- PASS: input hash: training_side_prep_lock
- PASS: input hash: prototype_signatures
- PASS: input hash: prototype_contributions
- PASS: input hash: prototype_windows
- PASS: input hash: snapshot_a_model
- PASS: input hash: snapshot_b_model
- PASS: input hash: binary_score_once_lock
- PASS: input hash: severity_score_once_lock
- PASS: input hash: transmission_score_once_lock
- PASS: input hash: recovered_materialization_builder
- PASS: input hash: feature_panel
- PASS: accepted identity and classes
- PASS: SNAPSHOT_A both prototype classes present
- PASS: SNAPSHOT_B both prototype classes present
- PASS: SNAPSHOT_A/EVT_GLB_2007_GFC signature constructible or explicit no-signal
- PASS: SNAPSHOT_A/EVT_GLB_2007_GFC matching snapshot cosine space
- PASS: SNAPSHOT_A/EVT_GLB_2010_EURO_DEBT signature constructible or explicit no-signal
- PASS: SNAPSHOT_A/EVT_GLB_2010_EURO_DEBT matching snapshot cosine space
- PASS: SNAPSHOT_A/EVT_GLB_2023_BANK_STRESS signature constructible or explicit no-signal
- PASS: SNAPSHOT_A/EVT_GLB_2023_BANK_STRESS matching snapshot cosine space
- PASS: SNAPSHOT_B/EVT_GLB_2010_EURO_DEBT signature constructible or explicit no-signal
- PASS: SNAPSHOT_B/EVT_GLB_2010_EURO_DEBT matching snapshot cosine space
- PASS: SNAPSHOT_B/EVT_GLB_2023_BANK_STRESS signature constructible or explicit no-signal
- PASS: SNAPSHOT_B/EVT_GLB_2023_BANK_STRESS matching snapshot cosine space
- PASS: holdout labels excluded from prototypes
- PASS: historical OOF signatures excluded
- PASS: forbidden predictive inputs absent
- PASS: snapshot-specific cosine only

## Future command

`python run04_materialization_prototype_cosine_runner_v1.py --mode execute-score-once --authorization "AKCEPTUJE RUN04 MATERIALIZATION PROTOTYPE COSINE SCORE-ONCE V1"`
