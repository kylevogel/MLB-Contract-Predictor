import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
import nn_data
import rnn_data
from rnn_model import ContractGRU
from train_rnn import run_seeds, train

ROOT = pathlib.Path(__file__).parents[1]


def _files(group):
    return (pd.read_csv(ROOT / f"data/processed/contracts_features_{group}.csv"),
            pd.read_csv(ROOT / f"data/processed/sequences_{group}.csv"))


@pytest.mark.parametrize("group", ["hitters", "pitchers"])
@pytest.mark.parametrize("seq_len", [3, 4, 5])
def test_shapes_rows_and_no_test_classes(group, seq_len):
    d = rnn_data.load_group(group, seq_len)
    n_stats = len(d.seq_names) - 1
    assert d.seq_train.shape == (len(d.base.X_train), seq_len, n_stats + 1)
    assert d.seq_val.shape == (len(d.base.X_val), seq_len, n_stats + 1)
    assert d.base.meta_train["offseason"].between(2014, 2021).all()
    assert d.base.meta_val["offseason"].between(2022, 2023).all()
    assert not set(nn_data.STATS[group]) & set(d.static_names) and "seasons_in_window" not in d.static_names


def test_seq_len_takes_the_most_recent_slots():
    features, sequences = _files("pitchers")
    d3, d5 = (rnn_data.prepare(features, sequences, "pitchers", n) for n in (3, 5))
    train_rows = features[features.offseason.between(2014, 2021)].index
    present = sequences.set_index("row_id").loc[train_rows, ["s3_present", "s4_present", "s5_present"]].to_numpy()
    assert (d3.seq_train[:, :, -1] == present).all()        # the present flags of s3, s4, s5, in order
    assert (d5.seq_train[:, 2:, -1] == present).all()
    assert (d3.seq_train[d3.seq_train[:, :, -1] == 0][:, :-1] == 0).all()  # missing seasons are all zeros


def test_scaling_uses_train_rows_only():
    features, sequences = _files("hitters")
    base = rnn_data.prepare(features, sequences, "hitters", 4)
    changed = sequences.copy()
    val_rows = features.index[features.offseason.between(2022, 2023)]
    changed.loc[changed.row_id.isin(val_rows), ["s5_war", "s5_pa"]] = 999.0
    other = rnn_data.prepare(features, changed, "hitters", 4)
    assert np.array_equal(base.seq_train, other.seq_train) and not np.array_equal(base.seq_val, other.seq_val)


def test_model_output_shapes():
    log_share, logits = ContractGRU(6, 20)(torch.zeros(7, 4, 6), torch.zeros(7, 20))
    assert log_share.shape == (7,) and logits.shape == (7, 5)


def test_two_epochs_and_same_seed_same_result():
    d = rnn_data.load_group("pitchers", 3)
    model, history = train(d, epochs=2)
    assert len(history) == 2
    a, b = (run_seeds(d, [3], epochs=3) for _ in range(2))
    pd.testing.assert_frame_equal(a, b)
    assert {"mae_usd_m", "r2_log", "years_balanced_accuracy"} <= set(a.columns)
