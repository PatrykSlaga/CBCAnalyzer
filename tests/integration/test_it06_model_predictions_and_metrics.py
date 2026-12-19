from training_logic import (
    CLINICAL_THRESHOLDS,
    DATASET_COLUMNS,
    RISK_CONDITIONS,
    TrainingLogic,
)


def test_it06_model_predictions_and_metrics(
    trained_cbc
):
    # Arrange
    case = trained_cbc

    # Act
    metrics = TrainingLogic.compute_metrics(
        case.y_test,
        case.predictions,
        case.prepared.X,
        case.prepared.y,
        case.prepared.cleaned,
        case.prepared.prep_info,
        CLINICAL_THRESHOLDS,
    )

    # Assert
    assert set(metrics) == (
        set(RISK_CONDITIONS) | {"global"}
    )

    assert (
        metrics["global"]["features"]
        == len(DATASET_COLUMNS)
    )

    assert (
        metrics["global"]["rows_after_cleaning"]
        == len(case.prepared.cleaned)
    )

    for target in RISK_CONDITIONS:
        for name in (
            "accuracy",
            "precision",
            "recall",
            "f1"
        ):
            assert 0.0 <= metrics[target][name] <= 1.0

        assert (
            sum(
                sum(row)
                for row in metrics[target]["confusion_matrix"]
            )
            == len(case.y_test)
        )