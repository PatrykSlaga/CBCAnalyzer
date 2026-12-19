import pandas as pd

from training_logic import TrainingLogic


def test_prediction_dataset_converts_numeric_strings():
    # Arrange - prepare test data
    df = pd.DataFrame({
        "WBC": ["5.5", "8.0"]
    })

    expected = [5.5, 8.0]

    # Act - convert prediction dataset
    _, X_pred = TrainingLogic.prepare_prediction_dataset(
        df, ["WBC"]
    )

    # Assert - verify values and data types
    assert X_pred["WBC"].tolist() == expected
    assert pd.api.types.is_numeric_dtype(X_pred["WBC"])