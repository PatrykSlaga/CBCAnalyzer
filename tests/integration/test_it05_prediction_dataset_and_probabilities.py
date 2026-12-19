from training_logic import (
    RISK_CONDITIONS,
    TrainingLogic,
)


def test_it05_prediction_dataset_and_probabilities(
    trained_cbc
):
    # Arrange
    raw_values = (
        trained_cbc.X_test.iloc[:3].astype(str)
    )

    # Act
    _, X_pred = TrainingLogic.prepare_prediction_dataset(
        raw_values,
        trained_cbc.artifacts.feature_columns
    )

    predictions = trained_cbc.model.predict(X_pred)

    probabilities = (
        trained_cbc.model.predict_proba(X_pred)
    )

    # Assert
    assert predictions.shape == (
        3,
        len(RISK_CONDITIONS)
    )

    assert len(probabilities) == len(RISK_CONDITIONS)

    for probabilities_per_target in probabilities:
        assert probabilities_per_target.shape == (3, 2)

        assert (
            probabilities_per_target >= 0
        ).all()

        assert (
            probabilities_per_target <= 1
        ).all()

        assert (
            (probabilities_per_target.sum(axis=1) - 1)
            .round(8) == 0
        ).all()