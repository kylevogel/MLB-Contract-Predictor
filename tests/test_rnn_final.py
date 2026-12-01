"""GRU --final mode (#107, D-24). Only the stand-in (train -> validation) is used; the 2024-2025 rows are never loaded."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
import final_test
import rnn_data
import train_rnn
from salary_scale import to_share

SETTINGS = {"seq_len": 5, "gru_hidden": 16, "dropout": 0.3, "weight_decay": 1e-4, "years_weight": 0.5}


@pytest.fixture(scope="module")
def stand_in():
    return rnn_data.load_final("pitchers", 5, final=False)


def test_stand_in_matches_the_validation_inputs(stand_in):
    """final=False fits on train and predicts validation, with exactly the inputs the tuned GRU was validated on."""
    d = rnn_data.load_group("pitchers", 5)
    assert np.array_equal(stand_in.seq_fit, d.seq_train) and np.array_equal(stand_in.seq_pred, d.seq_val)
    assert np.allclose(stand_in.static_fit, d.static_train) and np.allclose(stand_in.static_pred, d.static_val)
    assert set(stand_in.offseason_pred) <= {2022, 2023}
    features = pd.read_csv(rnn_data.ROOT / "data/processed/contracts_features_pitchers.csv")
    assert list(stand_in.row_id) == list(features.index[features.offseason.between(2022, 2023)])


def test_predictions_format_cap_and_determinism(stand_in):
    a = train_rnn.ensemble_predictions("pitchers", stand_in, epochs=3, settings=SETTINGS, seeds=range(2))
    b = train_rnn.ensemble_predictions("pitchers", stand_in, epochs=3, settings=SETTINGS, seeds=range(2))
    pd.testing.assert_frame_equal(a, b)  # same seeds, same output
    assert list(a.columns) == final_test.PREDICTION_COLUMNS and set(a.model) == {"rnn"}
    assert list(a.row_id) == list(stand_in.row_id) and a.years_class_pred.between(0, 4).all()
    assert (np.log(to_share(a.aav_pred_usd_m, stand_in.offseason_pred)) <= stand_in.y_log_share_fit.max() + 1e-6).all()


def test_refuses_without_final_and_refuses_to_overwrite(tmp_path):
    with pytest.raises(RuntimeError):
        train_rnn.write_test_predictions(final=False, out_dir=tmp_path)
    (tmp_path / "test_predictions_rnn.csv").write_text("already run\n")
    with pytest.raises(RuntimeError):
        train_rnn.write_test_predictions(final=True, out_dir=tmp_path)  # refuses before loading any test row
    assert (tmp_path / "test_predictions_rnn.csv").read_text() == "already run\n"


def test_final_settings_and_scoring_list():
    assert train_rnn.FINAL_EPOCHS == {"hitters": 101, "pitchers": 134}  # D-24
    assert list(train_rnn.FINAL_SEEDS) == [0, 1, 2, 3, 4]
    assert "rnn" in final_test.MODELS
