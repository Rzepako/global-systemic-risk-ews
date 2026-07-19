# Snapshot-aware corrected protocol results

## Status
Corrected rerun complete. Full-panel experiments now use Snapshot A = 108 columns and Snapshot B = 120 columns. The simple benchmark block remains valid because it uses only the frozen COMMON_10 columns, whose values are identical in the A and B panels.

## XGBoost / CatBoost benchmark
| candidate                                       | snapshot   | feature_scenario        |   feature_count |       f1 |   pr_auc |   roc_auc |   signal_rate |   event_coverage |   false_alert_blocks |
|:------------------------------------------------|:-----------|:------------------------|----------------:|---------:|---------:|----------:|--------------:|-----------------:|---------------------:|
| xgboost_fixed_i150_d4__common_10                | SNAPSHOT_A | COMMON_10               |              10 | 0.430769 | 0.564022 |  0.580609 |     0.150442  |         0.666667 |                    3 |
| catboost_fixed_i150_d4__common_10               | SNAPSHOT_A | COMMON_10               |              10 | 0.188679 | 0.729788 |  0.676763 |     0.0442478 |         0.333333 |                    0 |
| xgboost_fixed_i150_d4__full_snapshot_available  | SNAPSHOT_A | FULL_SNAPSHOT_AVAILABLE |             108 | 0        | 0.322158 |  0.259295 |     0.115044  |         0        |                    3 |
| catboost_fixed_i150_d4__full_snapshot_available | SNAPSHOT_A | FULL_SNAPSHOT_AVAILABLE |             108 | 0        | 0.351572 |  0.259455 |     0         |         0        |                    0 |
| xgboost_fixed_i150_d4__common_10                | SNAPSHOT_B | COMMON_10               |              10 | 0.296296 | 0.58128  |  0.728094 |     0.0454545 |         0.5      |                    0 |
| catboost_fixed_i150_d4__common_10               | SNAPSHOT_B | COMMON_10               |              10 | 0        | 0.389376 |  0.385953 |     0         |         0        |                    0 |
| xgboost_fixed_i150_d4__full_snapshot_available  | SNAPSHOT_B | FULL_SNAPSHOT_AVAILABLE |             120 | 0        | 0.242777 |  0.410702 |     0.0227273 |         0        |                    1 |
| catboost_fixed_i150_d4__full_snapshot_available | SNAPSHOT_B | FULL_SNAPSHOT_AVAILABLE |             120 | 0        | 0.244626 |  0.433445 |     0         |         0        |                    0 |

Interpretation: the full-panel tree models remain weak in both snapshots. Correcting Snapshot B to 120 columns does not create a competitive result; XGBoost/CatBoost do not challenge the Run04 layered logit narrative.

## Literature architecture comparison
| candidate                                                            | snapshot   | feature_scenario        |   feature_count |       f1 |   pr_auc |   roc_auc |   signal_rate |   event_coverage |   false_alert_blocks |
|:---------------------------------------------------------------------|:-----------|:------------------------|----------------:|---------:|---------:|----------:|--------------:|-----------------:|---------------------:|
| klr_signals_adaptation__common_10                                    | SNAPSHOT_A | COMMON_10               |              10 | 0.28125  | 0.470927 |  0.544071 |     0.141593  |         1        |                    6 |
| bussiere_fratzscher_multistate_adaptation__common_10                 | SNAPSHOT_A | COMMON_10               |              10 | 0.390805 | 0.473329 |  0.499359 |     0.345133  |         1        |                   13 |
| alessi_detken_usefulness_adaptation__common_10                       | SNAPSHOT_A | COMMON_10               |              10 | 0.142857 | 0.431047 |  0.510897 |     0.0707965 |         1        |                    4 |
| lang_peltonen_sarlin_regularized_adaptation__common_10               | SNAPSHOT_A | COMMON_10               |              10 | 0.266667 | 0.569588 |  0.619071 |     0.106195  |         1        |                    4 |
| klr_signals_adaptation__common_10                                    | SNAPSHOT_B | COMMON_10               |              10 | 0.318182 | 0.307159 |  0.537458 |     0.238636  |         1        |                   10 |
| bussiere_fratzscher_multistate_adaptation__common_10                 | SNAPSHOT_B | COMMON_10               |              10 | 0.333333 | 0.356165 |  0.462207 |     0.284091  |         1        |                   15 |
| alessi_detken_usefulness_adaptation__common_10                       | SNAPSHOT_B | COMMON_10               |              10 | 0.137931 | 0.267622 |  0.512709 |     0.0681818 |         1        |                    4 |
| lang_peltonen_sarlin_regularized_adaptation__common_10               | SNAPSHOT_B | COMMON_10               |              10 | 0.28     | 0.419011 |  0.570569 |     0.306818  |         1        |                   12 |
| klr_signals_adaptation__full_snapshot_available                      | SNAPSHOT_A | FULL_SNAPSHOT_AVAILABLE |             108 | 0.6      | 0.830754 |  0.798397 |     0.19469   |         1        |                    1 |
| bussiere_fratzscher_multistate_adaptation__full_snapshot_available   | SNAPSHOT_A | FULL_SNAPSHOT_AVAILABLE |             108 | 0.424242 | 0.523309 |  0.402724 |     0.743363  |         1        |                    5 |
| alessi_detken_usefulness_adaptation__full_snapshot_available         | SNAPSHOT_A | FULL_SNAPSHOT_AVAILABLE |             108 | 0.529412 | 0.602987 |  0.672115 |     0.176991  |         0.666667 |                    1 |
| lang_peltonen_sarlin_regularized_adaptation__full_snapshot_available | SNAPSHOT_A | FULL_SNAPSHOT_AVAILABLE |             108 | 0        | 0.364052 |  0.192949 |     0         |         0        |                    0 |
| klr_signals_adaptation__full_snapshot_available                      | SNAPSHOT_B | FULL_SNAPSHOT_AVAILABLE |             120 | 0.956522 | 0.986958 |  0.995318 |     0.261364  |         1        |                    1 |
| bussiere_fratzscher_multistate_adaptation__full_snapshot_available   | SNAPSHOT_B | FULL_SNAPSHOT_AVAILABLE |             120 | 0.395062 | 0.422028 |  0.531104 |     0.659091  |         1        |                    9 |
| alessi_detken_usefulness_adaptation__full_snapshot_available         | SNAPSHOT_B | FULL_SNAPSHOT_AVAILABLE |             120 | 0.529412 | 0.479249 |  0.680268 |     0.125     |         0.5      |                    1 |
| lang_peltonen_sarlin_regularized_adaptation__full_snapshot_available | SNAPSHOT_B | FULL_SNAPSHOT_AVAILABLE |             120 | 0.4      | 0.568373 |  0.719732 |     0.0795455 |         0.5      |                    1 |

Interpretation: the full-panel KLR adaptation remains the strongest literature-inspired comparator. In Snapshot B it uses 120 columns, keeps F1 = 0.9565 and event coverage = 1.0, but PR-AUC is corrected from the old 0.9923 to 0.9870. The result remains strong, but should be described as a post-hoc architecture comparison rather than as the frozen primary model.

## KLR feature-family robustness
| snapshot   | feature_family          |   feature_count |       f1 |       mcc |   pr_auc |   roc_auc |   signal_rate |   event_coverage |   false_alert_blocks |
|:-----------|:------------------------|----------------:|---------:|----------:|---------:|----------:|--------------:|-----------------:|---------------------:|
| SNAPSHOT_A | FULL_SNAPSHOT_AVAILABLE |             108 | 0.6      | 0.526959  | 0.830754 |  0.798397 |      0.19469  |         1        |                    1 |
| SNAPSHOT_A | COMMON_10               |              10 | 0.28125  | 0.113156  | 0.470927 |  0.544071 |      0.141593 |         1        |                    6 |
| SNAPSHOT_A | LEVEL_BASE              |              45 | 0.523077 | 0.489694  | 0.832615 |  0.826603 |      0.150442 |         0.666667 |                    0 |
| SNAPSHOT_A | CHANGE_BASE             |              45 | 0.444444 | 0.254112  | 0.652541 |  0.679808 |      0.212389 |         1        |                    8 |
| SNAPSHOT_A | AGGREGATE_LAGS          |              18 | 0.75     | 0.651951  | 0.837126 |  0.841506 |      0.283186 |         1        |                    2 |
| SNAPSHOT_A | NO_AGGREGATE            |              90 | 0.57971  | 0.509945  | 0.828327 |  0.801923 |      0.185841 |         1        |                    1 |
| SNAPSHOT_B | FULL_SNAPSHOT_AVAILABLE |             120 | 0.956522 | 0.941137  | 0.986958 |  0.995318 |      0.261364 |         1        |                    1 |
| SNAPSHOT_B | COMMON_10               |              10 | 0.318182 | 0.0917031 | 0.307159 |  0.537458 |      0.238636 |         1        |                   10 |
| SNAPSHOT_B | LEVEL_BASE              |              48 | 0.916667 | 0.886946  | 0.973206 |  0.989967 |      0.284091 |         1        |                    1 |
| SNAPSHOT_B | CHANGE_BASE             |              48 | 0.608696 | 0.470234  | 0.701631 |  0.861204 |      0.261364 |         1        |                    8 |
| SNAPSHOT_B | AGGREGATE_LAGS          |              24 | 0.938776 | 0.918579  | 0.977646 |  0.993311 |      0.295455 |         1        |                    1 |
| SNAPSHOT_B | NO_AGGREGATE            |              96 | 0.844444 | 0.791397  | 0.966741 |  0.988963 |      0.25     |         1        |                    1 |

### KLR training-side OOF and permutation diagnostics
| snapshot   |   evaluated_rows |   positive_rows |   signal_rate |        f1 |       mcc |   pr_auc |   roc_auc |
|:-----------|-----------------:|----------------:|--------------:|----------:|----------:|---------:|----------:|
| SNAPSHOT_A |               56 |              47 |        0      | 0         | 0         | 0.895918 |  0.567376 |
| SNAPSHOT_B |               80 |              47 |        0.0125 | 0.0416667 | 0.0942746 | 0.637599 |  0.54352  |

| snapshot   |   p_f1 |   p_mcc |   p_pr_auc |   null_f1_mean |   null_mcc_mean |
|:-----------|-------:|--------:|-----------:|---------------:|----------------:|
| SNAPSHOT_A |  0.154 |   0.08  |      0.38  |       0.487077 |        0.381984 |
| SNAPSHOT_B |  0.026 |   0.034 |      0.028 |       0.778905 |        0.722876 |

Interpretation: the holdout-style KLR result is strong, but training-side OOF and permutation diagnostics support conservative wording. The branch is a useful post-hoc robustness/alternative-architecture candidate, not a clean automatic replacement for the frozen Run04 core without a separately locked decision.

## KLR replacement branch with layers
### Binary
| snapshot   |   feature_count |       f1 |   pr_auc |   roc_auc |   signal_rate |   event_coverage |   false_alert_months |   false_alert_blocks |
|:-----------|----------------:|---------:|---------:|----------:|--------------:|-----------------:|---------------------:|---------------------:|
| SNAPSHOT_A |             108 | 0.6      | 0.830754 |  0.798397 |      0.19469  |                1 |                    1 |                    1 |
| SNAPSHOT_B |             120 | 0.956522 | 0.986958 |  0.995318 |      0.261364 |                1 |                    1 |                    1 |

### Severity
| snapshot   |   feature_count |       f1 |   pr_auc |   roc_auc |   signal_rate |   event_coverage |   false_alert_months |   false_alert_blocks |
|:-----------|----------------:|---------:|---------:|----------:|--------------:|-----------------:|---------------------:|---------------------:|
| SNAPSHOT_A |             108 | 0.366667 | 0.716756 |  0.75609  |      0.106195 |         0.666667 |                    1 |                    1 |
| SNAPSHOT_B |             120 | 0.702703 | 0.624337 |  0.599331 |      0.159091 |         1        |                    1 |                    1 |

### Transmission
| snapshot   | event_id                 |   signal_months | dominant_channel   |   mean_market_share |   mean_banking_share |   mean_macro_share |
|:-----------|:-------------------------|----------------:|:-------------------|--------------------:|---------------------:|-------------------:|
| SNAPSHOT_A | EVT_GLB_2007_GFC         |               1 | mixed              |           0.0329457 |            0.433627  |           0.533428 |
| SNAPSHOT_A | EVT_GLB_2010_EURO_DEBT   |               6 | mixed              |           0.3509    |            0.165796  |           0.483303 |
| SNAPSHOT_A | EVT_GLB_2023_BANK_STRESS |              14 | macro              |           0.305892  |            0.0224262 |           0.671682 |
| SNAPSHOT_B | EVT_GLB_2010_EURO_DEBT   |               8 | mixed              |           0.282044  |            0.218909  |           0.499047 |
| SNAPSHOT_B | EVT_GLB_2023_BANK_STRESS |              14 | macro              |           0.236505  |            0.0192471 |           0.744248 |

### Materialization
| snapshot   | event_id                 | onset      |   signal_months |   cosine_market |   cosine_institutional | predicted_class           |
|:-----------|:-------------------------|:-----------|----------------:|----------------:|-----------------------:|:--------------------------|
| SNAPSHOT_A | EVT_GLB_2007_GFC         | 2007-08-01 |               1 |        0.347113 |               0.130563 | MARKET_LED                |
| SNAPSHOT_A | EVT_GLB_2010_EURO_DEBT   | 2010-05-01 |               6 |        0.311361 |               0.164658 | MARKET_LED                |
| SNAPSHOT_A | EVT_GLB_2023_BANK_STRESS | 2023-03-01 |              14 |        0.242018 |               0.353001 | INSTITUTIONAL_BALANCE_LED |
| SNAPSHOT_B | EVT_GLB_2010_EURO_DEBT   | 2010-05-01 |               8 |        0.412088 |               0.307155 | MARKET_LED                |
| SNAPSHOT_B | EVT_GLB_2023_BANK_STRESS | 2023-03-01 |              14 |        0.170685 |               0.37631  | INSTITUTIONAL_BALANCE_LED |

Interpretation: the KLR branch remains operationally strong and interpretable. Snapshot B now has a legal 120-column full panel. Transmission is no longer implicitly capped at v17; v18 is assigned to macro. This strengthens the interpretation of the 2023 episode as macro-dominant/macro-heavy rather than merely mixed by omission.

## Old FULL108 vs corrected snapshot-aware full panel
| family       | snapshot   | candidate_new                                                        |   old_feature_count |   new_feature_count |   old_f1 |   new_f1 |   old_pr_auc |   new_pr_auc |   old_signal_rate |   new_signal_rate |   old_false_alert_blocks |   new_false_alert_blocks |
|:-------------|:-----------|:---------------------------------------------------------------------|--------------------:|--------------------:|---------:|---------:|-------------:|-------------:|------------------:|------------------:|-------------------------:|-------------------------:|
| xgb_catboost | SNAPSHOT_A | xgboost_fixed_i150_d4__full_snapshot_available                       |                 108 |                 108 | 0        | 0        |     0.322158 |     0.322158 |         0.115044  |         0.115044  |                        3 |                        3 |
| xgb_catboost | SNAPSHOT_A | catboost_fixed_i150_d4__full_snapshot_available                      |                 108 |                 108 | 0        | 0        |     0.351572 |     0.351572 |         0         |         0         |                        0 |                        0 |
| xgb_catboost | SNAPSHOT_B | xgboost_fixed_i150_d4__full_snapshot_available                       |                 108 |                 120 | 0        | 0        |     0.212477 |     0.242777 |         0.0227273 |         0.0227273 |                        1 |                        1 |
| xgb_catboost | SNAPSHOT_B | catboost_fixed_i150_d4__full_snapshot_available                      |                 108 |                 120 | 0        | 0        |     0.261364 |     0.244626 |         0         |         0         |                        0 |                        0 |
| literature   | SNAPSHOT_A | klr_signals_adaptation__full_snapshot_available                      |                 108 |                 108 | 0.6      | 0.6      |     0.830754 |     0.830754 |         0.19469   |         0.19469   |                        1 |                        1 |
| literature   | SNAPSHOT_A | bussiere_fratzscher_multistate_adaptation__full_snapshot_available   |                 108 |                 108 | 0.424242 | 0.424242 |     0.523309 |     0.523309 |         0.743363  |         0.743363  |                        5 |                        5 |
| literature   | SNAPSHOT_A | alessi_detken_usefulness_adaptation__full_snapshot_available         |                 108 |                 108 | 0.529412 | 0.529412 |     0.602987 |     0.602987 |         0.176991  |         0.176991  |                        1 |                        1 |
| literature   | SNAPSHOT_A | lang_peltonen_sarlin_regularized_adaptation__full_snapshot_available |                 108 |                 108 | 0        | 0        |     0.364052 |     0.364052 |         0         |         0         |                        0 |                        0 |
| literature   | SNAPSHOT_B | klr_signals_adaptation__full_snapshot_available                      |                 108 |                 120 | 0.956522 | 0.956522 |     0.992251 |     0.986958 |         0.261364  |         0.261364  |                        1 |                        1 |
| literature   | SNAPSHOT_B | bussiere_fratzscher_multistate_adaptation__full_snapshot_available   |                 108 |                 120 | 0.385542 | 0.395062 |     0.39129  |     0.422028 |         0.681818  |         0.659091  |                        8 |                        9 |
| literature   | SNAPSHOT_B | alessi_detken_usefulness_adaptation__full_snapshot_available         |                 108 |                 120 | 0.529412 | 0.529412 |     0.479249 |     0.479249 |         0.125     |         0.125     |                        1 |                        1 |
| literature   | SNAPSHOT_B | lang_peltonen_sarlin_regularized_adaptation__full_snapshot_available |                 108 |                 120 | 0.4      | 0.4      |     0.548097 |     0.568373 |         0.0795455 |         0.0795455 |                        1 |                        1 |

## Simple benchmark sanity check
The simple benchmark phase did not miss the v18 issue in a way that changes its results. It used COMMON_10, not the full panel. A direct equality check confirms that COMMON_10 values are identical between the A panel, the B panel and the A panel used by the chapter-4 benchmark script.

## Final methodological note
The corrected files should replace the older FULL108 descriptions wherever the text discusses full-panel ML, literature-inspired full-panel architectures, KLR robustness or the KLR replacement experiment. The old FULL108 name is accurate for Snapshot A only; for Snapshot B the defensible wording is FULL_SNAPSHOT_AVAILABLE or A=108/B=120.