import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
import nn_data
import train_nn as tn
from salary_scale import to_share

ROOT = pathlib.Path(__file__).parents[1]
# Every test here uses the stand-in (train -> validation); none passes final=True or --final to a run.


@pytest.fixture(autouse=True)
def restore_torch_globals():
    threads = torch.get_num_threads()
    yield
    torch.use_deterministic_algorithms(False)
    torch.set_num_threads(threads)


def _features(group):
    return pd.read_csv(ROOT / f"data/processed/contracts_features_{group}.csv")


def test_refuses_without_final(tmp_path):
    with pytest.raises(RuntimeError, match="--final"):
        tn.write_test_predictions(out_dir=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("argv", [["--final", "--group", "hitters"], ["--final", "--epochs", "3"], []])
def test_bad_arguments_rejected(argv, monkeypatch):
    monkeypatch.setattr(tn, "write_test_predictions", lambda **k: pytest.fail("must not run"))
    with pytest.raises(SystemExit):
        tn.main(argv)


@pytest.mark.parametrize("group", ["hitters", "pitchers"])
def test_stand_in_shape_cap_and_repeatable(group):
    df = _features(group)
    df.loc[df.offseason >= 2024, ["aav_nominal", "years_new"]] = [999.0, 15]  # must have no effect
    data = nn_data.prepare_final(df, group)
    a = tn.ensemble_predictions(group, data, epochs=3)
    b = tn.ensemble_predictions(group, nn_data.prepare_final(_features(group), group), epochs=3)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    val = df[df.offseason.between(2022, 2023)]
    train = df[df.offseason <= 2021]
    assert list(a.columns) == tn.FINAL_COLUMNS and list(a.row_id) == list(val.index)
    assert len(data.X_fit) == len(train)
    shares = to_share(a.aav_pred_usd_m, val.offseason)
    assert shares.max() <= to_share(train.aav_nominal, train.offseason).max() * (1 + 1e-5)
    assert a.years_class_pred.between(0, 4).all()


def test_fixed_epochs_match_validation_runs():
    chosen = pd.read_csv(ROOT / "results/nn_val_metrics.csv").set_index("group")["mean_best_epoch"]
    assert tn.FINAL_EPOCHS == {g: int(round(v)) for g, v in chosen.items()}


def test_final_path_on_fake_later_classes(tmp_path, monkeypatch):
    """Runs the final=True code on 2014-2023 rows, with copies of 2023 rows relabelled as 2024-2025."""
    def fake(group, final=False):
        df = _features(group)
        df = df[df.offseason <= 2023].reset_index(drop=True)
        later = df[df.offseason == 2023].head(8).assign(offseason=[2024, 2025] * 4)
        return nn_data.prepare_final(pd.concat([df, later], ignore_index=True), group, final)

    n_real = {g: int((_features(g).offseason <= 2023).sum()) for g in tn.FINAL_EPOCHS}
    assert all(len(fake(g, final=True).X_fit) == n for g, n in n_real.items())  # fits on train + validation
    monkeypatch.setattr(tn, "load_final", fake)
    out = tn.write_test_predictions(final=True, out_dir=tmp_path)
    assert list(out.columns) == tn.FINAL_COLUMNS and len(out) == 16 and (out.aav_pred_usd_m > 0).all()
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "test_predictions_nn.csv"), out)


def test_refuses_to_overwrite_before_loading(tmp_path, monkeypatch):
    (tmp_path / "test_predictions_nn.csv").write_text("kept")
    monkeypatch.setattr(tn, "load_final", lambda *a, **k: pytest.fail("must not load"))
    with pytest.raises(RuntimeError, match="already exists"):
        tn.write_test_predictions(final=True, out_dir=tmp_path)
    assert (tmp_path / "test_predictions_nn.csv").read_text() == "kept"
