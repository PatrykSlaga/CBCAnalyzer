# TC-03 - Reject empty training CSV

Typ: Negatywny
Priorytet: Wysoki

## Warunki wstępne
- Aplikacja jest uruchomiona.
- Przygotowano pusty plik empty_training.csv.

## Dane testowe
Plik: tests/manual/test_data/empty_training.csv
Zawartość: tylko nagłówki, zero rekordów.

## Kroki testowe
1. Otwórz zakładkę "Trening modelu".
2. Kliknij "Wczytaj dane treningowe".
3. Wybierz plik empty_training.csv.
4. Zatwierdź wybór.
5. Sprawdź wyświetlony komunikat.
6. Sprawdź status aplikacji.

## Oczekiwany rezultat
- Wyświetla się okno błędu.
- Komunikat zawiera:
  "Plik CSV jest pusty."
- Status:
  "Błąd wczytywania danych treningowych".
- Pusty plik nie zostaje przyjęty jako dane
  treningowe.

## Wynik rzeczywisty
Do uzupełnienia.

## Status
NOT RUN