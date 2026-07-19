# Globalny warstwowy system wczesnego ostrzegania przed kryzysami finansowymi

Repozytorium zawiera kod, zamrożone kontrakty i wyniki empiryczne wykorzystane w pracy magisterskiej Jakuba Gumuły pt. *Jak rozpoznawać zagrożenie kryzysem finansowym? Od wykrywania podatności do interpretacji ryzyka w globalnym, warstwowym systemie wczesnego ostrzegania* (2026).

## Cel i zakres badania

Celem pracy jest zaprojektowanie i empiryczna ocena systemu wczesnego
ostrzegania przed globalnymi kryzysami finansowymi, rozumianymi jako
materializacja narosłego ryzyka systemowego. Główne pytanie badawcze dotyczy
tego, czy odpowiednio szeroki kontekst historyczny pozwala rozpoznać przejście
systemu finansowego w stan podwyższonej podatności przez porównanie aktualnej
konfiguracji warunków makrofinansowych z okresami poprzedzającymi znane
epizody. System nie prognozuje dokładnej daty kryzysu ani kraju jego pierwszej
manifestacji.

Materiał wejściowy obejmuje 18 wskaźników dla 39 gospodarek od stycznia 1965 r.
do grudnia 2025 r. Surowa siatka zawiera 28 548 potencjalnych wierszy
kraj-miesiąc, z których po zastosowaniu reguł dostępności pozostaje 16 244.
Dane krajowe są przekształcane w chronologiczne agregaty globalne; finalny
model nie generuje odrębnych prognoz krajowych ani regionalnych.

## Architektura finalnego systemu

Pięć skryptów wykonawczych implementuje cztery funkcje systemu, a nie pięć
kolejnych modeli predykcyjnych:

1. rdzeń binarny przypisuje stan `calm` albo `watch`;
2. warstwa eskalacji wyodrębnia z aktywnego `watch` rzadszy stan `alert`;
3. warstwa atrybucji opisuje wkład grup cech `market/banking` w decyzję
   zamrożonego logitu;
4. warstwa podobieństwa do prototypów materializacji porównuje sygnaturę
   epizodu z klasami `MARKET_LED` i `INSTITUTIONAL_BALANCE_LED`.

Ostatnia funkcja wymaga dwóch kroków technicznych: przygotowania trzech
chronologicznych prototypów treningowych oraz późniejszego porównania
cosinusowego. Atrybucja i materializacja są niezależnymi warstwami
interpretacyjnymi. Nie zasilają rdzenia ani warstwy eskalacji, nie zasilają też
siebie nawzajem i nie stanowią odrębnych predykcji przyszłego kanału lub typu
kryzysu.

## Najszybszy start

Eksport został zweryfikowany w Pythonie 3.13.4. Dokładne wersje bibliotek
zapisano w `requirements.txt`: NumPy 2.3.0, pandas 2.3.0, SciPy 1.15.3,
scikit-learn 1.7.2, joblib 1.5.2, XGBoost 3.1.3 i CatBoost 1.2.10.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\verify_repository.py
python tests\test_recorded_reproduction.py
python scripts\present_results.py
```

`test_recorded_reproduction.py` odtwarza pięć modułów wykonawczych w katalogu
tymczasowym i wymaga dokładnej zgodności tabel z zapisanym Run04. Nie nadpisuje
wyników pracy. Wersje pakietów opisują środowisko publikacyjnej reprodukcji;
historyczne locki nie zawierają kompletnego zapisu wersji każdego środowiska
użytego podczas całego rozwoju projektu.

Oczekiwanym wynikiem dwóch kontroli są komunikaty
`REPOSITORY_INTEGRITY_PASS` i `RUN04_RECORDED_REPRODUCTION_PASS`. Uruchomienia
eksperymentalne zapisują nowe pliki w ignorowanym katalogu `reproduced/`, a nie
w `artifacts/`.

## Który skrypt odpowiada za co?

| Skrypt | Rola |
|---|---|
| `01_binary_watch.py` | H24, ranking czterech zmiennych, sześć interakcji, elastic-net logit, treningowa CDF i próg 0,675 |
| `02_severity_alert.py` | zamrożona eskalacja severity v22 i próg alert 0,700 |
| `03_transmission_attribution.py` | atrybucja `współczynnik × standaryzowana wartość` do grup market/banking |
| `04_prepare_materialization_prototypes.py` | treningowe sygnatury Nordic, Tequila i Asia tworzone w przestrzeni zamrożonych modeli |
| `05_materialization_prototype_cosine.py` | przypisanie podobieństwa do prototypów dla ocenianych epizodów; nie niezależna predykcja typu kryzysu |
| `06_simple_benchmarks.py` | proste punkty odniesienia z rozdziału 4 |
| `07_snapshot_aware_benchmarks.py` | poprawione porównania ML/literaturowe i eksperyment KLR: 108 cech w A, 120 w B |
| `selection_*.py` | kod fazy wyboru rodzin architektur; nie jest dowodem walidacji holdoutowej |
| `present_results.py` | czytelna prezentacja zapisanych wyników bez trenowania modeli |

> **Uwaga terminologiczna dotycząca warstwy eskalacji.** W kodzie warstwa
> eskalacji `watch/alert` zachowuje historyczną nazwę techniczną `severity`.
> W pracy nazwę tę zastąpiono terminem „warstwa eskalacji”, który trafniej
> opisuje jej funkcję i nie sugeruje bezpośredniego pomiaru dotkliwości
> przyszłego kryzysu. Identyfikatorów w kodzie nie zmieniano po fakcie, aby
> zachować autentyczność implementacji, ciągłość pochodzenia artefaktów oraz
> zgodność z zamrożonymi lockami i wynikami.

Dokładne powiązanie kodu, wejść i rezultatów opisano w [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Fazy badania i odpowiadające im skrypty

### Faza selekcji architektury - Run03 OOF

Poniższe skrypty są publikacyjnymi kopiami kodu końcowych etapów selekcji
architektury na danych rozwojowych OOF:

- `selection_binary_architecture.py` - końcowy kontrolowany bracket rdzenia
  `calm/watch`, przestrzeni cech, interakcji i polityki sygnału;
- `selection_severity_architecture.py` - wybór technicznej warstwy `severity`,
  nazywanej w pracy warstwą eskalacji `watch/alert`;
- `selection_transmission_attribution.py` - konstrukcja i audyt przyjętej
  atrybucji wkładów grup cech;
- `selection_materialization_architecture.py` - ukierunkowane porównanie
  wariantów reprezentacji sygnatur i podobieństwa do prototypów.

Wyniki OOF dokumentują selekcję architektury. Nie są wynikami walidacji
chronologicznej i nie stanowią wejściowych predykcji Run04.

Eksport nie zawiera całego historycznego drzewa Run03 ani wszystkich skryptów
wstępnego turnieju obejmującego między innymi modele drzewiaste i boostingowe.
Zawiera końcowy kod selekcyjny, kontrakt zwycięskiej architektury i wybrane
artefakty OOF potrzebne do prześledzenia decyzji. Nie należy zatem traktować
czterech plików `selection_*.py` jako kompletnego archiwum każdego wykonanego
eksperymentu rozwojowego.

### Faza walidacji chronologicznej - Run04 score-once

Po zamrożeniu architektury moduły odtworzono w dwóch stanach wiedzy historycznej
z barierami czasowymi i bez ponownego wyboru progów:

- `01_binary_watch.py` - rekonstrukcja i jednorazowa ocena rdzenia binarnego;
- `02_severity_alert.py` - chronologiczna rekonstrukcja warstwy eskalacji;
- `03_transmission_attribution.py` - atrybucja decyzji zamrożonego modelu;
- `04_prepare_materialization_prototypes.py` - budowa prototypów wyłącznie z
  dopuszczalnej historii treningowej;
- `05_materialization_prototype_cosine.py` - zastosowanie zamrożonej reguły
  podobieństwa do zdarzeń holdout.

Snapshot A kończy uczenie przed oknem poprzedzającym GFC i ocenia GFC, kryzys
strefy euro oraz napięcia bankowe z 2023 r. Snapshot B włącza poznaną etykietę
GFC do historii uczącej, a następnie ocenia kryzys strefy euro i napięcia z
2023 r. Snapshot B jest kontrolowanym eksperymentem aktualizacji wiedzy
historycznej, a nie symulacją ciągłego wdrożenia działającego w czasie
rzeczywistym przed GFC.

Rdzeń binarny i warstwa eskalacji podlegają ocenie predykcyjnej w zamrożonej
walidacji chronologicznej. Moduły `03`-`05` stosują w tych samych barierach
czasowych warstwy interpretacyjne, ale nie mają niezależnych celów uczących,
które pozwalałyby na traktowanie ich jako odrębnie zwalidowanych predyktorów.

### Eksperymenty pomocnicze po zamrożeniu

`06_simple_benchmarks.py` i `07_snapshot_aware_benchmarks.py` realizują
porównania opisane w rozdziale 4, w tym benchmarki proste, porównania ML,
adaptacje z literatury oraz eksperyment z rdzeniem KLR. Nie należą do wyboru
finalnego Run04 i nie zmieniają jego zamrożonych wyników.

## Struktura

- `scripts/` - oczyszczone, przenośne kopie kodu obliczeniowego;
- `data/features/` - pochodne panele cech A, B i profil pełny;
- `data/registries/` - rejestr zdarzeń, polityka etykiet i kalendarze masek;
- `artifacts/run04/` - locki i zapisane wyniki finalnego pipeline'u; w kopiach
  tekstowych zanonimizowano wyłącznie lokalne ścieżki i nazwy robocze;
- `artifacts/benchmarks_*` - wyniki porównań z rozdziału 4;
- `artifacts/architecture_selection/` - kontrakt zwycięskiej architektury i wybrane eksporty OOF;
- `tests/` - kontrola kontraktów i dokładna reprodukcja zapisanych tabel;
- `docs/` - metodologia, pochodzenie kodu, claim ceiling i audyt publikacyjny.

## Granica twierdzeń

Run04 jest zamrożoną walidacją chronologiczną wcześniej wybranej architektury.
Nie jest nietkniętą ani niezależną walidacją zewnętrzną, ponieważ architektura
i reguły operacyjne pochodzą z wcześniejszej selekcji OOF prowadzonej w obrębie
tej samej ogólnej historii empirycznej. Określenie `external-style`, zachowane w
części historycznych locków, nie podnosi statusu badania do walidacji
zewnętrznej; w pracy 2.0 przyjęto ściślejsze określenie „zamrożona walidacja
chronologiczna”. Warstwa atrybucji opisuje wkład cech, nie przyczynowy kanał
transmisji, a materializacja oznacza podobieństwo do trzech prototypów, nie
niezależnie zwalidowaną klasyfikację typu kryzysu. Szczegółowe ograniczenia
znajdują się w [docs/CLAIM_CEILING.md](docs/CLAIM_CEILING.md).

## Dane i reprodukcja

Repozytorium udostępnia pochodne panele niezbędne do kontroli finalnego
pipeline'u. Nie zawiera pełnych kopii surowych baz BIS, FRED, Banku Światowego
i MFW. Ich wykorzystanie oraz reguły dostępności opisuje praca 2.0; dołączone
manifesty dokumentują kontrakty i hashe publikowanych artefaktów, ale nie
zastępują kompletnego archiwum pozyskania wszystkich danych źródłowych. Pliki
`artifacts/` są zapisanym materiałem empirycznym, a nowe uruchomienia powinny
trafiać wyłącznie do ignorowanego katalogu `reproduced/`.

Szczegółowy opis udostępnionych plików, sposobu ich wykorzystania i ograniczeń
redystrybucji znajduje się w [data/README.md](data/README.md).

## Wykorzystanie narzędzi generatywnych

Narzędzia generatywne wspierały implementację kodu, automatyzację testów,
generowanie raportów kontrolnych, porównywanie wyników, porządkowanie
dokumentacji i korektę językową. Autor określał cele, dostarczał dane i kontekst
metodologiczny, definiował dopuszczalne operacje i metryki, zatwierdzał plany
eksperymentów oraz podejmował decyzje wpływające na finalną architekturę.
Narzędzia AI nie rozstrzygały samodzielnie o poprawności metodologicznej, a
treści generowane nie były danymi wejściowymi modeli ani źródłem etykiet.
Wyniki w repozytorium pochodzą z wykonania kodu i są kontrolowane przez locki,
hashe oraz test dokładnej reprodukcji. Odpowiedzialność za interpretację i
zgodność opisu z przebiegiem badania pozostaje po stronie autora.

## Integralność

`ARTIFACT_MANIFEST.csv` zawiera SHA-256 każdego publikowanego pliku poza samym manifestem. Kontrola:

```powershell
python scripts\verify_repository.py
```

Historyczne locki zachowują parametry i hashe źródłowe. Absolutne ścieżki
lokalnego komputera zanonimizowano w kopiach publikacyjnych, a skrypty
rozwiązują pliki względem katalogu repozytorium.

Prosty benchmark losowy używa 2000 replikacji na snapshot. Raportowane odsetki
64,95% i 60,15% odpowiadają temu ustawieniu.

## Cytowanie

Metadane cytowania maszynowego zapisano w `CITATION.cff`. Przywołując kod,
należy podać autora, tytuł repozytorium, rok 2026, numer wydania oraz docelowy
adres repozytorium GitHub.
