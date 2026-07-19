# Pochodzenie i niezmienność wyników

Zapisane wyniki pochodzą z zamrożonego Run04 utworzonego na podstawie architektury wybranej w Run03 OOF. OOF dostarczył nazwę architektury, stałą logikę konstrukcji cech i ustalone polityki; predykcje OOF, sygnatury OOF ani etykiety przyszłych zdarzeń nie były wejściami do Run04.

Pliki w `artifacts/run04/` zachowują wyniki, parametry i hashe źródłowe.
W publikacyjnych kopiach tekstowych zanonimizowano wyłącznie absolutne ścieżki
lokalnego komputera oraz neutralizowano historyczne nazwy robocze. Nie
zmieniono wartości liczbowych, modeli ani wyników. Skrypty w `scripts/` są
wersjami publikacyjnymi z przenośnym rozwiązywaniem ścieżek. Test reprodukcji
wykazuje identyczność finalnych tabel wynikowych.

Historyczne locki zachowują oryginalne hashe i treść kontraktów, natomiast
lokalne ścieżki zastąpiono ścieżkami repozytoryjnymi albo oznaczeniem
`historical_source/`. Locki pozostają dowodem kontraktu score-once, a nie
konfiguracją lokalnego komputera autora.
