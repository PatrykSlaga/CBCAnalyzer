import pandas as pd

from training_logic import (
    CLINICAL_THRESHOLDS,
    DATASET_COLUMNS,
    TrainingLogic,
)


def test_it02_csv_cleaning_and_risk_labels(
    tmp_path,
    synthetic_cbc_frame
):
    # Arrange
    valid = synthetic_cbc_frame.iloc[0].to_dict()

    low_hgb = {
        **valid,
        "HGB": 11.0
    }

    missing = {
        **valid,
        "WBC": None
    }

    df = pd.DataFrame(
        [
            valid,
            {col: None for col in DATASET_COLUMNS},
            missing,
            low_hgb
        ],
        columns=DATASET_COLUMNS
    )

    csv_path = tmp_path / "sample_with_missing.csv"
    df.to_csv(csv_path, index=False)

    # Act
    original = pd.read_csv(csv_path)

    cleaned, X, y, info = (
        TrainingLogic.prepare_training_dataset(
            original,
            CLINICAL_THRESHOLDS
        )
    )

    # Assert
    assert info["dropped_all_empty_rows"] == 1
    assert info["dropped_missing_rows"] == 1

    assert len(cleaned) == len(X) == len(y) == 2

    assert y["anemia_general"].tolist() == [0, 1]