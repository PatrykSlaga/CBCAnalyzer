# TC-08 - Batch prediction without ML model

Typ: Negatywny
Priorytet: Wysoki

## Warunki wstępne
- Aplikacja została uruchomiona ponownie.
- Nie wytrenowano ani nie wczytano modelu.

## Dane testowe
Plik: cbc_dataframe.csv

## Kroki testowe
1. Otwórz zakładkę "Predykcja CSV".
2. Kliknij "Wczytaj CSV do predykcji".
3. Wybierz plik cbc_dataframe.csv.
4. Zatwierdź wybór.
5. Kliknij "Uruchom predykcję z CSV".
6. Sprawdź komunikat ostrzegawczy.

## Oczekiwany rezultat
- Aplikacja wyświetla ostrzeżenie "Brak modelu".
- Komunikat zawiera:
  "Najpierw wytrenuj lub wczytaj model."
- Predykcja nie zostaje wykonana.
- Nie jest wyświetlane okno zapisu wyników.
- Nie powstaje nowy plik wynikowy CSV.

## Wynik rzeczywisty
Do uzupełnienia.

## Status
NOT RUN