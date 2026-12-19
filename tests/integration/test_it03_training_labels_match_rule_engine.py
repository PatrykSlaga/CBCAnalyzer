from training_logic import (
    CLINICAL_THRESHOLDS,
    RISK_CONDITIONS,
    TrainingLogic,
)


def test_it03_training_labels_match_rule_engine(
    synthetic_cbc_frame
):
    # Arrange
    custom_thresholds = {
        **CLINICAL_THRESHOLDS,
        "HGB_LOW": 14.5,
        "WBC_HIGH": 8.0
    }

    # Act
    _, _, targets, _ = (
        TrainingLogic.prepare_training_dataset(
            synthetic_cbc_frame,
            custom_thresholds
        )
    )

    flagged = TrainingLogic.apply_rule_based_detection(
        synthetic_cbc_frame,
        custom_thresholds
    )

    # Assert
    for risk_name in RISK_CONDITIONS:
        assert (
            targets[risk_name].tolist()
            ==
            flagged[f"rule_{risk_name}"].tolist()
        )

    assert targets["anemia_general"].iloc[0] == 1

    assert (
        flagged["rule_infection_inflammation"].iloc[0]
        == 0
    )