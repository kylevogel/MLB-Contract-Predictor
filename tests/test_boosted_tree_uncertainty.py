import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np
import pandas as pd
import pytest
import boosted_tree as bt
import boosted_tree_uncertainty as bu
from salary_scale import to_share

ROOT = pathlib.Path(__file__).parents[1]


def _toy(n, offseason, contract_type, position, aav, years):
    return pd.DataFrame({"offseason": [offseason] * n, "contract_type": [contract_type] * n,
                         "position": [position] * n, "aav_nominal": aav, "years_new": years})


def test_naive_uses_train_median_and_mode_per_pair():
    train = pd.concat([_toy(3, 2019, "free_agent", "SP", [10.0, 20.0, 30.0], [1, 3, 3]),
                       _toy(2, 2019, "extension_arb", "RP", [2.0, 4.0], [2, 2])])
    val = pd.concat([_toy(1, 2022, "free_agent", "SP", [99.0], [9]),      # validation values ignored
                     _toy(1, 2022, "extension_veteran", "RP", [1.0], [1])])  # unseen pair -> fallback
    aav, bucket = bu.naive_predictions(train, val, "pitchers")
    share_sp = np.exp(np.median(np.log(to_share([10.0, 20.0, 30.0], [2019] * 3))))
    assert to_share(aav, val["offseason"])[0] == pytest.approx(share_sp)
    assert bucket[0] == 2  # class of 3 years, the most common for free-agent SP in train
    all_share = np.exp(np.median(np.log(to_share(train["aav_nominal"], train["offseason"]))))
    assert to_share(aav, val["offseason"])[1] == pytest.approx(all_share)


def test_bootstrap_fixed_seed_and_ranges():
    rng = np.random.default_rng(1)
    aav = rng.uniform(1, 30, 80)
    years = rng.integers(1, 8, 80)
    model = (aav * rng.uniform(0.98, 1.02, 80), bu.years_bucket(years))  # near-perfect predictions
    naive = (np.full(80, np.median(aav)), np.zeros(80, dtype=int))
    a = bu.bootstrap_compare(aav, years, model, naive, "hitters", n_boot=200)
    b = bu.bootstrap_compare(aav, years, model, naive, "hitters", n_boot=200)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == bu.COLUMNS and list(a["metric"]) == bu.METRICS
    assert (a["boosted_tree_ci_low"] <= a["boosted_tree_ci_high"]).all()
    r2 = a.set_index("metric").loc["r2_log"]
    assert r2["share_trees_better"] == 1.0 and r2["difference_ci_low"] > 0  # near-perfect model beats a constant


def test_no_2024_2025_rows_loaded(monkeypatch):
    seen = []
    real = bt.load_group
    monkeypatch.setattr(bt, "load_group", lambda g: seen.append(real(g)) or seen[-1])
    chosen = pd.read_csv(ROOT / "results/boosted_tree_val_metrics.csv").set_index("group")
    bu.run_group("pitchers", chosen.loc["pitchers"], n_boot=5)
    assert set(seen[0]) == {"train", "val"}
    assert all(p["offseason"].max() <= 2023 for p in seen[0].values())


def test_point_estimates_match_committed_tree_results():
    out = pd.read_csv(ROOT / "results/boosted_tree_val_uncertainty.csv")
    chosen = pd.read_csv(ROOT / "results/boosted_tree_val_metrics.csv").set_index("group")
    assert list(out.columns) == bu.COLUMNS
    assert sorted(set(out["group"])) == ["hitters", "pitchers"] and len(out) == 2 * len(bu.METRICS)
    for row in out.itertuples():
        assert row.boosted_tree == pytest.approx(chosen.loc[row.group, row.metric])
