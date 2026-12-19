from pathlib import Path

import pandas as pd

from training_logic import (
    CLINICAL_THRESHOLDS,
    DATASET_COLUMNS,
    RISK_CONDITIONS,
    TrainingLogic,
)


def test_it01_real_csv_load_and_prepare():
    # Arrange
    csv_path = (
        Path(__file__).resolve().parents[2]
        / "cbc_dataframe.csv"
    )

    # Act
    original = pd.read_csv(csv_path, nrows=500)

    cleaned, X, y, prep_info = (
        TrainingLogic.prepare_training_dataset(
            original, CLINICAL_THRESHOLDS
        )
    )

    # Assert
    assert len(cleaned) > 0

    assert X.shape == (
        len(cleaned),
        len(DATASET_COLUMNS)
    )

    assert list(y.columns) == list(RISK_CONDITIONS)
    assert not X.isna().any().any()

    assert (
        prep_info["rows_after_cleaning"]
        == len(cleaned)
    )

    assert (
        prep_info["dropped_all_empty_rows"]
        + prep_info["dropped_missing_rows"]
        + len(cleaned)
        == len(original)
    )