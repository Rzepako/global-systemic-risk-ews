# Run04 Transmission Attribution Protocol Lock V1

Status: `LOCKED_AWAITING_TRANSMISSION_ATTRIBUTION_AUTHORIZATION`

## Identity

Recovered builder: `preserved_paths/run03_global_transmission_layer_v1.py`.

Accepted method: `coefficient_x_standardized_value_refit`. Run04 uses the stronger locked equivalent: coefficients and preprocessing are read directly from the already fitted, hashed binary joblibs. No model is refitted and no endpoint is trained.

## Attribution

For every locked interaction feature, the adapter reconstructs its value using the stored design and medians, applies the stored imputer and scaler, and multiplies the standardized value by the stored logistic coefficient. Interactions spanning market and banking allocate signed and absolute contribution equally between both groups.

The largest absolute group is `market` or `banking`; a top-minus-second share gap below 0.15 yields `mixed`. Missing or negligible known contribution yields `unresolved`. Confidence equals known-contribution coverage multiplied by the top-minus-second share gap. These are attribution rules, not crisis predictions or causal claims.

## Guards

No event, target, onset, lead, severity class, materialization field or prior transmission label enters attribution. Transmission output cannot feed materialization or any predictive model. Severity is optional only as a later reporting join for `alert_signal`; no executed severity score-once artifact currently enters this lock.

Dry-run verifies hashes, schemas and dimensional compatibility only. It produces no final attribution.

