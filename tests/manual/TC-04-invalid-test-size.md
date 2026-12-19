# TC-04 - Invalid training test size

Typ: Negatywny
Priorytet: Wysoki

## Warunki wstępne
- Aplikacja jest uruchomiona.
- Wczytano poprawny plik cbc_dataframe.csv.

## Dane testowe
Test size: 0.9
Random state: 42

## Kroki testowe
1. Otwórz zakładkę "Trening modelu".
2. W polu "Rozmiar zbioru testowego" wpisz 0.9.
3. W polu "Losowość podziału" wpisz 42.
4. Kliknij "Rozpocznij trening modelu".
5. Sprawdź komunikat błędu.
6. Sprawdź status aplikacji.

## Oczekiwany rezultat
- Trening nie zostaje rozpoczęty.
- Pojawia się okno "Błąd treningu".
- Komunikat zawiera:
  "Test size powinien być w zakresie 0.1 - 0.5."
- Status aplikacji: "Błąd treningu".

## Wynik rzeczywisty
Do uzupełnienia.

## Status
NOT RUN