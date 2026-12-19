from unittest.mock import Mock

from main import ExtendedCBCAnemiaApp

from training_logic import (
    CLINICAL_THRESHOLDS,
    DATASET_COLUMNS,
    RISK_CONDITIONS,
)


def test_it10_gui_single_patient_ml_and_rules(
    monkeypatch,
    trained_cbc
):
    # Arrange
    app = ExtendedCBCAnemiaApp.__new__(
        ExtendedCBCAnemiaApp
    )

    app.artifacts = trained_cbc.artifacts

    row = trained_cbc.X_test.iloc[0].to_dict()

    app.manual_input_vars = {
        col: Mock()
        for col in DATASET_COLUMNS
    }

    for col in DATASET_COLUMNS:
        app.manual_input_vars[col].get.return_value = (
            str(row[col])
        )

    app.threshold_vars = {
        key: Mock()
        for key in CLINICAL_THRESHOLDS
    }

    for key, value in CLINICAL_THRESHOLDS.items():
        app.threshold_vars[key].get.return_value = (
            str(value)
        )

    app.write_single_prediction = Mock()
    app.write_results = Mock()
    app.set_status = Mock()

    error_dialog = Mock()

    monkeypatch.setattr(
        "main.messagebox.showerror",
        error_dialog
    )

    # Act
    app.predict_single_patient()

    # Assert
    app.set_status.assert_called_once_with(
        "Wykonano analizę pojedynczego pacjenta"
    )

    report = (
        app.write_single_prediction.call_args.args[0]
    )

    assert "ANALIZA POJEDYNCZEGO PACJENTA" in report
    assert "Wynik modelu ML:" in report
    assert "Wynik reguł klinicznych:" in report
    assert "prawdopodobieństwo" in report

    assert all(
        risk["description"] in report
        for risk in RISK_CONDITIONS.values()
    )

    app.write_results.assert_called_once_with(
        report
    )

    error_dialog.assert_not_called()