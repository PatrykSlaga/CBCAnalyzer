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

def test_macrocytic_anemia_combined_conditions():
    # Arrange - prepare test data
    df = pd.DataFrame({
        "HGB": [11.9, 11.9, 12.0, 11.9],
        "MCV": [101.0, 100.0, 101.0, 99.0]
    })

    expected = [1, 0, 0, 0]

    # Act - execute macrocytic anemia detection rule
    result = RISK_CONDITIONS["macrocytic_anemia"]["rule"](
        df, CLINICAL_THRESHOLDS
    )

    # Assert - verify detection results
    assert result.tolist() == expected

def test_infection_inflammation_wbc_thresholds():
    # Arrange - prepare test data
    df = pd.DataFrame({
        "WBC": [3.9, 4.0, 7.0, 11.0, 11.1]
    })

    expected = [1, 0, 0, 0, 1]

    # Act - execute infection detection rule
    result = RISK_CONDITIONS["infection_inflammation"]["rule"](
        df, CLINICAL_THRESHOLDS
    )

    # Assert - verify detection results
    assert result.tolist() == expected

def test_thrombocytopenia_plt_threshold():
    # Arrange - prepare test data
    df = pd.DataFrame({
        "PLT": [149.0, 150.0, 151.0]
    })

    expected = [1, 0, 0]

    # Act - execute thrombocytopenia detection rule
    result = RISK_CONDITIONS["thrombocytopenia"]["rule"](
        df, CLINICAL_THRESHOLDS
    )

    # Assert - verify detection results
    assert result.tolist() == expected

def test_thrombocytosis_plt_threshold():
    # Arrange - prepare test data
    df = pd.DataFrame({
        "PLT": [449.0, 450.0, 451.0]
    })

    expected = [0, 0, 1]

    # Act - execute thrombocytosis detection rule
    result = RISK_CONDITIONS["thrombocytosis"]["rule"](
        df, CLINICAL_THRESHOLDS
    )

    # Assert - verify detection results
    assert result.tolist() == expected

def test_dehydration_hct_or_hgb_threshold():
    # Arrange - prepare test data
    df = pd.DataFrame({
        "HCT": [53.0, 52.0, 52.0, 53.0],
        "HGB": [17.0, 17.6, 17.5, 17.6]
    })

    expected = [1, 1, 0, 1]

    # Act - execute dehydration detection rule
    result = RISK_CONDITIONS["dehydration"]["rule"](
        df, CLINICAL_THRESHOLDS
    )

    # Assert - verify detection results
    assert result.tolist() == expected

def test_erythrocytosis_rbc_or_hgb_threshold():
    # Arrange - prepare test data
    df = pd.DataFrame({
        "RBC": [6.1, 6.0, 6.0, 6.1],
        "HGB": [17.0, 17.6, 17.5, 17.6]
    })

    expected = [1, 1, 0, 1]

    # Act - execute erythrocytosis detection rule
    result = RISK_CONDITIONS["erythrocytosis"]["rule"](
        df, CLINICAL_THRESHOLDS
    )

    # Assert - verify detection results
    assert result.tolist() == expected

def test_metabolic_disorder_combined_conditions():
    # Arrange - prepare test data
    df = pd.DataFrame({
        "RDW": [15.0, 15.0, 15.0, 14.5, 15.0],
        "WBC": [12.0, 7.0, 7.0, 12.0, 11.0],
        "PLT": [300.0, 451.0, 300.0, 451.0, 450.0]
    })

    expected = [1, 1, 0, 0, 0]

    # Act - execute metabolic disorder detection rule
    result = RISK_CONDITIONS["metabolic_disorder"]["rule"](
        df, CLINICAL_THRESHOLDS
    )

    # Assert - verify detection results
    assert result.tolist() == expected

