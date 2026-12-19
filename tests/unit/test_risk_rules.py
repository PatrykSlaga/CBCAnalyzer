import pandas as pd

from training_logic import CLINICAL_THRESHOLDS, RISK_CONDITIONS


def test_anemia_general_hgb_threshold():
    # Arrange - prepare test data
    df = pd.DataFrame({
        "HGB": [11.9, 12.0, 12.1]
    })

    expected = [1, 0, 0]

    # Act - execute the anemia detection rule
    result = RISK_CONDITIONS["anemia_general"]["rule"](
        df, CLINICAL_THRESHOLDS
    )

    # Assert - verify the result
    assert result.tolist() == expected

def test_iron_deficiency_anemia_combined_conditions():
    # Arrange - prepare test data
    df = pd.DataFrame({
        "HGB": [11.0, 12.0, 11.0, 11.0],
        "MCV": [79.0, 79.0, 80.0, 79.0],
        "MCHC": [31.0, 31.0, 31.0, 32.0]
    })

    expected = [1, 0, 0, 0]

    # Act - execute the iron deficiency anemia rule
    result = RISK_CONDITIONS["iron_deficiency_anemia"]["rule"](
        df, CLINICAL_THRESHOLDS
    )

    # Assert - verify the result
    assert result.tolist() == expected


