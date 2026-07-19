# Reprodukcja

## Reprodukcja finalnego Run04

```powershell
python tests\test_recorded_reproduction.py
```

Test uruchamia obliczenia w katalogu tymczasowym i porównuje tekstową reprezentację każdej komórki z zapisanymi wynikami. Obejmuje binary, severity, transmission, prototypy i materialization.

## Kontrola kontraktów

```powershell
python tests\test_contracts.py
```

Kontrola potwierdza rozmiary paneli 108/120, progi 0,675/0,700 i status końcowego audytu kontaminacji.

## Prezentacja wyników bez obliczeń

```powershell
python scripts\present_results.py
```

## Benchmarki

```powershell
python scripts\06_simple_benchmarks.py
python scripts\07_snapshot_aware_benchmarks.py
```

Nowe wyniki trafiają do `reproduced/`. Zapisane tabele pracy w `artifacts/` pozostają niezmienne.

## Pełna rekonstrukcja od surowych źródeł

Eksport nie redystrybuuje wszystkich surowych danych zewnętrznych. Dlatego gwarantowany zakres reprodukcji zaczyna się od zahashowanych pochodnych paneli cech. Reguły publikacyjnych lagów, dostępności i agregacji opisano w pracy oraz kontraktach źródłowych.
