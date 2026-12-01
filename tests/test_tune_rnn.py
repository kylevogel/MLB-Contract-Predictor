import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import pandas as pd
import pytest

pytest.importorskip("torch")
import rnn_data
import tune_rnn as tr


def test_grid_is_kyles_budget():
    grid = tr.settings_grid()
    assert len(grid) == 48 and {g["seq_len"] for g in grid} == {3, 4, 5}


def test_pick_best_uses_kyles_rule():
    final = pd.DataFrame([
        {"seq_len": 3, "gru_hidden": 16, "dropout": .1, "weight_decay": 1e-4, "years_weight": .5,
         "mae_log": 0.500, "years_balanced_accuracy": 0.40},
        {"seq_len": 5, "gru_hidden": 32, "dropout": .3, "weight_decay": 1e-3, "years_weight": 1.0,
         "mae_log": 0.504, "years_balanced_accuracy": 0.45},   # within 0.005: tied, better length -> chosen
        {"seq_len": 4, "gru_hidden": 32, "dropout": .3, "weight_decay": 1e-4, "years_weight": .5,
         "mae_log": 0.510, "years_balanced_accuracy": 0.60},   # not tied
    ])
    assert tr.pick_best(final) == {"seq_len": 5, "gru_hidden": 32, "dropout": .3, "weight_decay": 1e-3,
                                   "years_weight": 1.0}


def test_no_playing_time_drops_pa_and_ip():
    for group, col in (("hitters", "pa"), ("pitchers", "ip")):
        with_pt, without = rnn_data.load_group(group, 3), rnn_data.load_group(group, 3, playing_time=False)
        assert col in with_pt.seq_names and col not in without.seq_names
        assert without.seq_train.shape[2] == with_pt.seq_train.shape[2] - 1
        assert without.base.meta_val["offseason"].between(2022, 2023).all()


def test_short_training_run():
    s = {"seq_len": 3, "gru_hidden": 16, "dropout": 0.1, "weight_decay": 1e-4, "years_weight": 0.5}
    data = rnn_data.load_group("pitchers", 3)
    model, history = tr.train(data, epochs=2, **{k: v for k, v in s.items() if k != "seq_len"})
    aav, bucket = tr.predict_val(model, data)
    assert len(aav) == len(data.base.meta_val) and set(bucket) <= set(range(5)) and len(history) == 2
