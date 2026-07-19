# Mapa kodu do metodyki pracy

## Selekcja architektury - Run03 OOF

| Warstwa | Skrypt publikacyjny | Rola |
|---|---|---|
| Binary watch | `scripts/selection_binary_architecture.py` | porównanie rodzin rdzenia, cech, interakcji i polityk sygnału |
| Eskalacja | `scripts/selection_severity_architecture.py` | wybór zamrożonej reguły `watch/alert` |
| Atrybucja | `scripts/selection_transmission_attribution.py` | wybór sposobu grupowania wkładów cech |
| Materializacja | `scripts/selection_materialization_architecture.py` | wybór sygnatur i podobieństwa prototypowego |

Skrypty te należą do końcowych etapów fazy rozwojowej OOF. Eksport nie zawiera
całego historycznego turnieju Run03. Ich wyniki nie są walidacją chronologiczną
ani wejściowymi predykcjami Run04.

## Walidacja chronologiczna - Run04 score-once

| Element metodyki | Kod | Główne wejścia | Zapisany rezultat |
|---|---|---|---|
| Rejestr zdarzeń i H24 | `scripts/01_binary_watch.py: build_calendar` | `data/registries/` | kalendarz `state`, `eligible`, `y` w tabelach miesięcznych |
| Ranking 4 zmiennych | `univariate_rank_scores` | 10 kierunkowych średnich zmian ryzyka | `design.top_columns` w modelach joblib |
| 6 interakcji parami | `make_top_pair_products` | cztery lokalnie wybrane cechy | macierz finalnego logitu |
| Binary watch | `fit_and_score_snapshot` | panel A, protokół Run04 | `artifacts/run04/01_binary_watch/` |
| Severity alert | `scripts/02_severity_alert.py` | binary watch + panel cech | `artifacts/run04/02_severity_alert/` |
| Atrybucja transmission | `scripts/03_transmission_attribution.py` | model binary, scaler, wartości cech | `artifacts/run04/03_transmission_attribution/` |
| Prototypy materialization | `scripts/04_prepare_materialization_prototypes.py` | modele A/B + trzy zdarzenia treningowe | `artifacts/run04/04_materialization_prototypes/` |
| Klasyfikacja materialization | `scripts/05_materialization_prototype_cosine.py` | prototypy + sygnatury holdout | `artifacts/run04/05_materialization_classification/` |
| Benchmarki proste | `scripts/06_simple_benchmarks.py` | wspólny kontrakt 10 cech | `artifacts/benchmarks_simple/` |
| Benchmarki pełnego ML i literaturowe | `scripts/07_snapshot_aware_benchmarks.py` | 108 cech A, 120 cech B | `artifacts/benchmarks_snapshot_aware/` |

Skrypty `06_simple_benchmarks.py` i `07_snapshot_aware_benchmarks.py` są
eksperymentami porównawczymi po zamrożeniu, a nie częścią selekcji finalnego
Run04 ani jego score-once.
