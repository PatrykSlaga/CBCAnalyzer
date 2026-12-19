from training_logic import (
    CLINICAL_THRESHOLDS,
    RISK_CONDITIONS,
    TrainingLogic,
)


def test_it07_metrics_and_report_generation(
    trained_cbc
):
    # Arrange
    metrics = trained_cbc.metrics

    # Act
    report = TrainingLogic.format_report(
        metrics,
        trained_cbc.artifacts.feature_columns,
        CLINICAL_THRESHOLDS,
    )

    # Assert
    assert "KOMPLEKSOWY RAPORT ANALIZY CBC" in report

    assert (
        f"Liczba wykrywanych schorzeń: {len(RISK_CONDITIONS)}"
        in report
    )

    assert (
        f"Liczba pacjentów po czyszczeniu: "
        f"{len(trained_cbc.prepared.cleaned)}"
        in report
    )

    assert "HGB_LOW: 12.0" in report

    for key in RISK_CONDITIONS:
        assert key.upper().replace("_", " ") in report

    assert "interpretacji lekarskiej" in report