# RUN03 OOF WINNING ARCHITECTURE CONTRACT V1

Created: 2026-07-02T18:00:50

## Status

```text
RUN03_OOF_WINNING_ARCHITECTURE_FROZEN_V1
```

This folder is the isolated accepted OOF presentation architecture.

It is not the whole Run03 project tree.

## Hard rule for agents

```text
Do not scan parent folders.
Do not import alternative models.
Do not use files outside this frozen folder unless the human explicitly adds them.
```

## Binary EWS

Selected model:

```text
ablogit_market_banking_change_mean_top_pairs_k4_elasticnet_C0.1_r0.8
```

Feature universe:

```text
market_banking_change_mean + fold-local top_pairs_k4 interactions
```

Threshold:

```text
0.675
```

Signal-rate policy cap:

```text
0.4
```

Headline OOF metrics:

```text
event_recall = 6/6
mean_f1 = 0.846626
precision = 0.907895
recall = 0.793103
specificity = 0.933333
balanced_accuracy = 0.863218
MCC = 0.739463
PR-AUC = 0.917204
ROC-AUC = 0.893596
```

Headline strict evaluation events:

```text
EVT_GLB_1990_NORDIC_BANKING
EVT_GLB_1994_TEQUILA
EVT_GLB_1997_ASIAN
EVT_GLB_2007_GFC
EVT_GLB_2010_EURO_DEBT
EVT_GLB_2023_BANK_STRESS
```

## Canonical source lock

```text
source = 04_transmission/monthly_model_derived_transmission.csv
score_col = raw_score_refit
signal_col = binary_signal
alert_col = alert_signal
rows = 384
signal_months = 152
signal_rate = 0.3958333333
alert_months = 26
```

## Severity

Selected method:

```text
pca_short_h_v22 / min_signal_h12_cap075_age0_p1
```

Severity is an independent alert/intensity layer. It is not an input to materialization.

## Transmission

Transmission is a model-derived attribution layer. It is not an input to materialization.

## Materialization

Materialization is an independent prototype-based head.

Allowed classes:

```text
MARKET_LED
INSTITUTIONAL_BALANCE_LED
```

Forbidden class name:

```text
INSTITUTIONAL_BALANCE_SHEET_LED
```

Main LOGO:

```text
event_signature_prototype_cosine
fold-local feature selection
event_accuracy = 5/6
balanced_accuracy = 0.875
MCC = 0.707107
error = EVT_GLB_2010_EURO_DEBT
```

Temporal audit:

```text
robust centroid cosine variant
rolling_event_n = 4
rolling_event_accuracy = 1.0
rolling_balanced_accuracy = 1.0
MCC = 1.0
```

## Architecture

Correct:

```text
canonical final EWS signal-block evidence
    +--> transmission head
    +--> materialization head
```

Forbidden:

```text
signal -> transmission -> materialization
```

## Important unresolved issue

This folder freezes the accepted OOF presentation architecture.

It does not automatically resolve whether the original binary training target was:

```text
strict6 only
```

or:

```text
policy9 target with strict6 independent evaluation
```

No downstream agent may silently import `registry_policy_v2` or other policy files from the parent tree to decide this.

If target reconstruction is required, it must be performed only from explicitly provided artifacts or after a human adds the necessary target-generation source files to this folder.
