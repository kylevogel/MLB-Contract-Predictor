import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
import boosted_tree_uncertainty as bu
import nn_uncertainty as nu

ROOT = pathlib.Path(__file__).parents[1]


def test_seed_mean_and_fixed_bootstrap():
    rng = np.random.default_rng(1)
    aav = rng.uniform(1, 30, 60)
    years = rng.integers(1, 8, 60)
    preds = [(aav * f, bu.years_bucket(years)) for f in (1.01, 1.03)]
    naive = (np.full(60, np.median(aav)), np.zeros(60, dtype=int))
    a = nu.bootstrap_compare(aav, years, preds, naive, "hitters", n_boot=50)
    pd.testing.assert_frame_equal(a, nu.bootstrap_compare(aav, years, preds, naive, "hitters", n_boot=50))
    row = a.set_index("metric").loc["mae_usd_m"]
    assert row["nn"] == pytest.approx(0.02 * aav.mean())  # mean of the 1% and 3% errors
    assert row["share_nn_better"] == 1.0


def test_committed_values_match_the_other_results_files():
    out = pd.read_csv(ROOT / "results/nn_val_uncertainty.csv")
    nn = pd.read_csv(ROOT / "results/nn_val_metrics.csv").set_index("group")
    trees = pd.read_csv(ROOT / "results/boosted_tree_val_uncertainty.csv").set_index(["group", "metric"])
    assert list(out.columns) == nu.COLUMNS and len(out) == 2 * len(bu.METRICS)
    for row in out.itertuples():
        assert row.nn == pytest.approx(nn.loc[row.group, row.metric], abs=1e-6)
        for col in ("naive", "naive_ci_low", "naive_ci_high"):  # same baseline, same resamples
            assert getattr(row, col) == pytest.approx(trees.loc[(row.group, row.metric), col])
