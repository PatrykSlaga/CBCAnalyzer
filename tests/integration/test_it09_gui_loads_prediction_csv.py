from unittest.mock import Mock

from gui_build_data import CBCAnemiaApp
from training_logic import DATASET_COLUMNS


def test_it09_gui_loads_prediction_csv(
    tmp_path,
    monkeypatch,
    synthetic_cbc_frame
):
    # Arrange
    file_path = tmp_path / "patients.csv"

    synthetic_cbc_frame.iloc[:3].to_csv(
        file_path,
        index=False
    )

    app = CBCAnemiaApp.__new__(CBCAnemiaApp)

    app.prediction_file_var = Mock()
    app.write_data_info = Mock()
    app.set_status = Mock()

    error_dialog = Mock()

    monkeypatch.setattr(
        "gui_build_data.filedialog.askopenfilename",
        lambda **kw: str(file_path)
    )

    monkeypatch.setattr(
        "gui_build_data.messagebox.showerror",
        error_dialog
    )

    # Act
    app.load_prediction_csv()

    # Assert
    assert app.prediction_path == str(file_path)
    assert len(app.prediction_df) == 3

    assert (
        list(app.prediction_df.columns)
        == DATASET_COLUMNS
    )

    app.prediction_file_var.set.assert_called_once_with(
        str(file_path)
    )

    assert (
        "Liczba wierszy: 3"
        in app.write_data_info.call_args.args[0]
    )

    app.set_status.assert_called_once_with(
        "Wczytano dane do predykcji"
    )

    error_dialog.assert_not_called()