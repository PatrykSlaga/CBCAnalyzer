# TC-09 - Batch prediction and CSV export

Typ: Pozytywny
Priorytet: Krytyczny

## Warunki wstępne
- Aplikacja jest uruchomiona.
- Wczytano model z TC-06.
- Dostępny jest plik prediction_sample.csv.

## Dane testowe
Plik wejściowy: prediction_sample.csv
Liczba rekordów: 5
Plik wyjściowy: TC09_predictions.csv

## Kroki testowe
1. Otwórz zakładkę "Predykcja CSV".
2. Kliknij "Wczytaj CSV do predykcji".
3. Wskaż prediction_sample.csv.
4. Kliknij "Uruchom predykcję z CSV".
5. Wybierz lokalizację zapisu wyników.
6. Zapisz jako TC09_predictions.csv.
7. Sprawdź komunikat aplikacji.
8. Otwórz plik wynikowy.

## Oczekiwany rezultat
- Predykcja zostaje wykonana bez błędów.
- Status: "Predykcja zakończona".
- Pojawia się komunikat "Sukces".
- Powstaje plik TC09_predictions.csv.
- Plik zawiera 5 rekordów.
- Plik zawiera oryginalne parametry CBC.
- Plik zawiera dodatkowe kolumny:
  ML_Prediction_anemia_general
  ML_Probability_anemia_general
  rule_anemia_general
- Analogiczne kolumny występują
  dla pozostałych reguł ryzyka.

## Wynik rzeczywisty
Do uzupełnienia.

## Status
NOT RUN