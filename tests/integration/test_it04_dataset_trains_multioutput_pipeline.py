import pandas as pd

from training_logic import RISK_CONDITIONS


def test_it04_dataset_trains_multioutput_pipeline(
    trained_cbc
):
    # Arrange
    dataset = trained_cbc.prepared

    # Act
    pipeline = trained_cbc.model

    predictions = pipeline.predict(
        trained_cbc.X_test
    )

    # Assert
    assert list(pipeline.named_steps) == [
        "imputer",
        "scaler",
        "classifier"
    ]

    assert (
        len(pipeline.named_steps["classifier"].estimators_)
        == len(RISK_CONDITIONS)
    )

    assert predictions.shape == (
        len(trained_cbc.X_test),
        len(dataset.y.columns)
    )

    assert (
        len(trained_cbc.X_train)
        + len(trained_cbc.X_test)
        == len(dataset.X)
    )

    assert set(pd.unique(predictions.ravel())) <= {0, 1}