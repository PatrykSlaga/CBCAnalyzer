# TC-10 - Single patient rule-based analysis

Typ: Pozytywny
Priorytet: Wysoki

## Warunki wstępne
- Aplikacja została uruchomiona ponownie.
- Nie wczytano ani nie wytrenowano modelu.
- Formularz analizy pacjenta jest pusty.

## Dane testowe
Dane z przycisku "Wypełnij przykładem".

## Kroki testowe
1. Otwórz zakładkę "Analiza ręczna".
2. Kliknij "Wypełnij przykładem".
3. Sprawdź, czy pola CBC zostały uzupełnione.
4. Kliknij "Analizuj pacjenta".
5. Sprawdź sekcję "Wynik analizy pacjenta".
6. Sprawdź status aplikacji.

## Oczekiwany rezultat
- Wszystkie pola formularza zostają uzupełnione.
- Wyświetla się wynik analizy.
- Raport zawiera:
  "ANALIZA POJEDYNCZEGO PACJENTA".
- Sekcja ML informuje o braku modelu.
- Widoczna jest sekcja:
  "Wynik reguł klinicznych".
- Dla przykładowych danych reguły nie
  wykrywają podwyższonego ryzyka.
- Status:
  "Wykonano analizę pojedynczego pacjenta".

## Wynik rzeczywisty
Do uzupełnienia.

## Status
NOT RUN