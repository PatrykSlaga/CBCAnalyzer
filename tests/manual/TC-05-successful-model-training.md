# TC-05 - Successful ML model training

Typ: Pozytywny
Priorytet: Krytyczny

## Warunki wstępne
- Aplikacja jest uruchomiona.
- Wczytano poprawny plik cbc_dataframe.csv.

## Dane testowe
Test size: 0.2
Random state: 42
Progi kliniczne: domyślne

## Kroki testowe
1. Otwórz zakładkę "Trening modelu".
2. Ustaw "Rozmiar zbioru testowego" na 0.2.
3. Ustaw "Losowość podziału" na 42.
4. Pozostaw domyślne progi kliniczne.
5. Kliknij "Rozpocznij trening modelu".
6. Sprawdź komunikat po zakończeniu treningu.
7. Otwórz zakładkę "Dane i raport".
8. Sprawdź wygenerowany raport.

## Oczekiwany rezultat
- Proces trenowania kończy się bez błędu.
- Pojawia się okno informacyjne "Gotowe".
- Status: "Model został wytrenowany".
- Raport zawiera:
  "KOMPLEKSOWY RAPORT ANALIZY CBC".
- Raport zawiera informacje o 9 regułach ryzyka.
- Widoczne są metryki modelu, np. Accuracy,
  Precision, Recall oraz F1-Score.

## Wynik rzeczywisty
Do uzupełnienia.

## Status
NOT RUN