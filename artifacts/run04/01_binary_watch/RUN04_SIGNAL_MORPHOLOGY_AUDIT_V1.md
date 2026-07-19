# Run04 signal morphology audit v1

Status: **DIAGNOSTIC_COMPLETE_NO_MODEL_CHANGE**

Diagnostic only. The model, scores, threshold and signal decisions were not changed.

## Signal accounting

| Snapshot | All signals | Eligible signals | Ineligible signals | Signal blocks | False-alert blocks | Isolated blocks | Median block | Max block |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SNAPSHOT_A | 21 | 6 | 15 | 17 | 2 | 14 | 1.0 | 3 |
| SNAPSHOT_B | 36 | 11 | 25 | 27 | 5 | 19 | 1.0 | 3 |

## Signal categories

- SNAPSHOT_A: active_crisis_signal=10, precrisis_true_signal=4, recovery_signal=2, calm_false_alert=2, hard_exclusion_signal=2, right_censored_signal=1
- SNAPSHOT_B: deployment_embargo_signal=12, active_crisis_signal=7, calm_false_alert=6, precrisis_true_signal=5, recovery_signal=4, hard_exclusion_signal=2

## Events

### SNAPSHOT_A

| Event | Onset | Evaluable months | All H24 signals | Eligible H24 signals | First signal | Lead | Result |
|---|---|---:|---|---|---|---:|---|
| EVT_GLB_2007_GFC | 2007-08 | 24 | 2006-07, 2006-12, 2007-04 | 2006-07, 2006-12, 2007-04 | 2006-07 | 13 | HIT |
| EVT_GLB_2010_EURO_DEBT | 2010-05 | 10 | 2008-07, 2008-08, 2008-10, 2008-11, 2008-12 | none | none | NA | MISS |
| EVT_GLB_2023_BANK_STRESS | 2023-03 | 14 | 2021-12, 2022-12 | 2022-12 | 2022-12 | 3 | HIT |

### SNAPSHOT_B

| Event | Onset | Evaluable months | All H24 signals | Eligible H24 signals | First signal | Lead | Result |
|---|---|---:|---|---|---|---:|---|
| EVT_GLB_2010_EURO_DEBT | 2010-05 | 9 | 2008-07, 2008-08, 2008-10, 2008-12, 2009-01, 2009-04, 2009-10, 2010-01, 2010-04 | 2009-10, 2010-01, 2010-04 | 2009-10 | 7 | HIT |
| EVT_GLB_2023_BANK_STRESS | 2023-03 | 14 | 2021-12, 2022-12, 2023-01 | 2022-12, 2023-01 | 2022-12 | 3 | HIT |

## Random-dot diagnostic

This is a Monte Carlo morphology diagnostic, not a formal p-value.

| snapshot   | diagnostic_only   |   random_seed |   simulations |   eligible_months |   eligible_signals_placed |   positive_months |   observed_positive_month_hits |   observed_event_coverage |   tested_event_count |   random_mean_positive_month_hits |   random_mean_event_coverage |   diagnostic_probability_positive_hits_ge_observed |   diagnostic_probability_event_coverage_ge_observed |   diagnostic_probability_joint_ge_observed | interpretation_limit                                     |
|:-----------|:------------------|--------------:|--------------:|------------------:|--------------------------:|------------------:|-------------------------------:|--------------------------:|---------------------:|----------------------------------:|-----------------------------:|---------------------------------------------------:|----------------------------------------------------:|-------------------------------------------:|:---------------------------------------------------------|
| SNAPSHOT_A | True              |      20260702 |        100000 |               113 |                         6 |                48 |                              4 |                         2 |                    3 |                           2.54623 |                      1.75891 |                                            0.21032 |                                             0.64436 |                                    0.19848 | Monte Carlo random-dot diagnostic; not a formal p-value. |
| SNAPSHOT_B | True              |      20260703 |        100000 |                88 |                        11 |                23 |                              5 |                         2 |                    2 |                           2.87534 |                      1.59063 |                                            0.11925 |                                             0.61762 |                                    0.11274 | Monte Carlo random-dot diagnostic; not a formal p-value. |

## Clustering and calendar concentration

- SNAPSHOT_A: mostly isolated by block count; isolated blocks 14/17, median length 1.0, maximum 3. Eligible Nov-Dec concentration ratio versus the eligible calendar is 3.767; December signals=4.
- SNAPSHOT_B: mostly isolated by block count; isolated blocks 19/27, median length 1.0, maximum 3. Eligible Nov-Dec concentration ratio versus the eligible calendar is 2.000; December signals=4.

## Thesis-ready interpretation

Sygnały miały przede wszystkim charakter punktowy: pojedyncze miesiące stanowiły 82.4% bloków w Snapshot A i 70.4% w Snapshot B, a żaden blok nie przekroczył trzech miesięcy. Spośród sygnałów kwalifikowanych 4/6 w A oraz 5/11 w B przypadało na dodatnie miesiące H24. Losowe rozmieszczenie tej samej liczby punktów osiągało co najmniej obserwowane pokrycie zdarzeń w 64.4% i 61.8% symulacji, dlatego samego event coverage nie należy utożsamiać z silną organizacją prognostyczną. Jednocześnie widoczna jest koncentracja listopad-grudzień, odpowiednio 3.77 i 2.00 razy większa od udziału tych miesięcy w kwalifikowanym kalendarzu. Wynik należy zatem interpretować łącznie przez lead time, liczbę trafionych miesięcy, bloki fałszywych alarmów i morfologię sygnału, bez zmiany zamrożonego modelu lub progu.
