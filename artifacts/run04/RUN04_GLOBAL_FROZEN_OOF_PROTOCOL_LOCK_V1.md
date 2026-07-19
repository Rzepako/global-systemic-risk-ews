# Run04 global frozen OOF protocol lock v1

Status: **LOCKED_NO_EXECUTION_AUTHORIZATION**

This lock freezes the policy9 target + strict6 evaluation contract and the exact Run03 OOF winning binary architecture. It does not authorize training or holdout scoring.

## Frozen decisions

- Panel: `variable_directional_v1_A` for both snapshots, confirmed by the frozen source lock.
- Model: elastic-net logistic, C=0.1, l1_ratio=0.8, saga, seed 42.
- Features: market_banking_change_mean, fold-local top_pairs_k4, raw=False, stack=none.
- Score: training empirical CDF, fixed threshold 0.675, cap 0.4 as a reporting guard.
- Snapshot A tests GFC, Euro Debt and 2023 from a pre-GFC fit.
- Snapshot B adds GFC H24 after onset and tests Euro Debt and 2023.
- COVID is never a target and is excluded from metrics.

## Execution gate

Only `--mode dry-run` may be executed before human authorization.
The later score-once command is printed in the dry audit but must not be run without a new explicit human instruction.
