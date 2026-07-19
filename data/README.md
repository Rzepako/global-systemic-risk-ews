# Dane udostępnione w repozytorium

Katalog zawiera wyłącznie pochodne panele i rejestry potrzebne do audytu oraz
odtworzenia finalnego pipeline'u. Nie zawiera pełnych surowych baz pobranych od
dostawców zewnętrznych.

## Zawartość

- `features/variable_directional_v1_A.pkl` - profil dostępności Snapshotu A,
  732 miesiące i 108 kolumn;
- `features/variable_directional_v1_B.pkl` - profil dostępności Snapshotu B,
  732 miesiące i 120 kolumn;
- `features/variable_directional_v1_all.pkl` - pełny pochodny panel techniczny;
- `features/feature_contract_accounting_v1.csv` - kontrakt cech;
- `registries/` - rejestr zdarzeń, polityka etykiet oraz kalendarze masek.

## Sposób wykorzystania

Nazwy wymaganych plików są zapisane w `scripts/repo_paths.py`, a ich role w
`docs/CODE_MAP.md`. Test `tests/test_recorded_reproduction.py` wykorzystuje te
pliki do kontrolowanego odtworzenia wyników Run04 w katalogu tymczasowym.

## Pochodzenie i ograniczenia

Panele są przetworzonym materiałem badawczym, a nie kopią pełnych baz
źródłowych BIS, FRED, Banku Światowego i MFW. Reguły konstrukcji i dostępności
publikacyjnej opisano w pracy magisterskiej 2.0. Dołączone kontrakty i manifesty
dokumentują publikowane wejścia oraz ich hashe, lecz nie są kompletnym
archiwum pobrania surowych danych. Warunki dalszego wykorzystania pochodnych
paneli należy interpretować łącznie z warunkami dostawców danych źródłowych.

W żadnej kolumnie metadanych nie wykorzystano predykcji OOF, wyników holdout
ani przyszłych etykiet jako cech predykcyjnych. Kontrolę tego założenia zawiera
`artifacts/run04/contamination_audit/`.
