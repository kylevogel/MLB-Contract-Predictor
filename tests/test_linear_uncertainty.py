import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np
import pandas as pd
import pytest
import linear_model as lm
import linear_uncertainty as lu

ROOT = pathlib.Path(__file__).parents[1]
COMMITTED = pd.read_csv(ROOT / "results/linear_val_uncertainty.csv")


def test_columns_named_for_linear():
    assert {"linear", "linear_ci_low", "linear_ci_high", "share_linear_better", "naive"} <= set(COMMITTED.columns)
    assert not any("tree" in c for c in COMMITTED.columns)
    assert list(COMMITTED.group.unique()) == ["hitters", "pitchers"]


def test_linear_values_match_linear_val_metrics():
    chosen = pd.read_csv(ROOT / "results/linear_val_metrics.csv").set_index("group")
    for _, r in COMMITTED.iterrows():
        assert r.linear == pytest.approx(chosen.loc[r.group, r.metric])


def test_naive_matches_the_trees_naive_baseline():
    """Same rule on the same validation contracts, so the naive numbers must agree with #64's file."""
    trees = pd.read_csv(ROOT / "results/boosted_tree_val_uncertainty.csv").set_index(["group", "metric"])
    for _, r in COMMITTED.iterrows():
        assert r.naive == pytest.approx(trees.loc[(r.group, r.metric), "naive"])


def _data_with_corrupted_test_rows():
    """Real hitter and pitcher files with the test classes (2024-2025) corrupted, to prove they are unused."""
    data = lm.load_data()
    return {g: df.assign(aav_nominal=np.where(df.offseason >= 2024, 999.0, df.aav_nominal),
                         years_new=np.where(df.offseason >= 2024, 15, df.years_new)) for g, df in data.items()}


def test_fixed_seed_identical_and_no_test_rows():
    data = _data_with_corrupted_test_rows()
    a = lu.run_group(data["pitcher"], "pitcher", n_boot=20)
    b = lu.run_group(data["pitcher"], "pitcher", n_boot=20)
    pd.testing.assert_frame_equal(a, b)
    clean = lu.run_group(data["pitcher"][data["pitcher"].offseason <= 2023], "pitcher", n_boot=20)
    pd.testing.assert_frame_equal(a, clean)  # corrupting 2024-2025 rows changes nothing
