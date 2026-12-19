from types import SimpleNamespace

import pytest
import pandas as pd

from training_logic import (
    CLINICAL_THRESHOLDS,
    DATASET_COLUMNS,
    TrainingArtifacts,
    TrainingLogic,
)


@pytest.fixture(scope="module")
def synthetic_cbc_frame():
    """Deterministic synthetic examples; no clinical validity is implied."""
    baseline = {
        "WBC": 7.0, "LY%": 30.0, "MO%": 7.0, "NE%": 60.0,
        "EO%": 2.0, "BA%": 1.0, "LY#": 2.1, "MO#": 0.5,
        "NE#": 4.2, "EO#": 0.15, "BA#": 0.05, "RBC": 4.7,
        "HGB": 14.0, "HCT": 42.0, "MCV": 90.0, "MCHC": 34.0,
        "MCH": 30.0, "RDW": 13.0, "PLT": 250.0, "MPV": 9.5,
    }

    scenarios = [
        {},
        {"HGB": 10.5},
        {"HGB": 10.0, "MCV": 72.0, "MCHC": 29.0},
        {"HGB": 10.0, "MCV": 110.0},
        {"WBC": 15.0},
        {"WBC": 2.5},
        {"PLT": 70.0},
        {"PLT": 510.0},
        {"HCT": 58.0},
        {"RBC": 6.5},
        {"RDW": 17.0, "WBC": 15.0},
        {"RDW": 17.0, "PLT": 510.0},
        {"HGB": 18.5},
        {"RDW": 15.0},
    ]

    rows = [
        {**baseline, **scenario}
        for _ in range(12)
        for scenario in scenarios
    ]

    return pd.DataFrame(rows, columns=DATASET_COLUMNS)


@pytest.fixture(scope="module")
def prepared_cbc(synthetic_cbc_frame):
    cleaned, X, y, prep_info = (
        TrainingLogic.prepare_training_dataset(
            synthetic_cbc_frame, CLINICAL_THRESHOLDS
        )
    )

    return SimpleNamespace(
        cleaned=cleaned,
        X=X,
        y=y,
        prep_info=prep_info
    )


@pytest.fixture(scope="module")
def trained_cbc(prepared_cbc):
    pipeline, X_train, X_test, y_train, y_test, predictions = (
        TrainingLogic.train_model(
            prepared_cbc.X,
            prepared_cbc.y,
            test_size=0.25,
            random_state=42
        )
    )

    metrics = TrainingLogic.compute_metrics(
        y_test,
        predictions,
        prepared_cbc.X,
        prepared_cbc.y,
        prepared_cbc.cleaned,
        prepared_cbc.prep_info,
        CLINICAL_THRESHOLDS,
    )

    report = TrainingLogic.format_report(
        metrics,
        list(prepared_cbc.X.columns),
        CLINICAL_THRESHOLDS
    )

    artifacts = TrainingArtifacts(
        model=pipeline,
        feature_columns=list(prepared_cbc.X.columns),
        target_columns=list(prepared_cbc.y.columns),
        report_text=report,
        metrics=metrics,
        thresholds=CLINICAL_THRESHOLDS.copy(),
    )

    return SimpleNamespace(
        prepared=prepared_cbc,
        model=pipeline,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        predictions=predictions,
        metrics=metrics,
        report=report,
        artifacts=artifacts,
    )