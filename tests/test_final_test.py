"""final_test.py on made-up contracts and predictions only: the real 2024-2025 rows are never read."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np
import pandas as pd
import pytest
import final_test as ft

POSITIONS = {"hitters": ["C", "SS", "CF", "DH"], "pitchers": ["SP", "RP"]}
TYPES = ["free_agent", "extension_arb"]


def _features(group: str, rng) -> pd.DataFrame:
    n = 12 * 8  # 8 made-up contracts per offseason, 2014-2025
    return pd.DataFrame({
        "offseason": np.repeat(np.arange(2014, 2026), 8),
        "pos_group": ft.GROUPS[group],
        "position": rng.choice(POSITIONS[group], n),
        "contract_type": rng.choice(TYPES, n),
        "aav_nominal": rng.uniform(0.8, 30.0, n).round(2),
        "years_new": rng.integers(1, 8, n),
    })


def _predictions(features: dict, model: str, rng, exact: bool = False) -> pd.DataFrame:
    rows = []
    for g, f in features.items():
        test = f[f["offseason"] >= 2024]
        aav = test["aav_nominal"].to_numpy() * (1 if exact else rng.uniform(0.7, 1.3, len(test)))
        years = ft.bu.years_bucket(test["years_new"]) if exact else rng.integers(0, 5, len(test))
        rows.append(pd.DataFrame({"model": model, "group": g, "row_id": test.index, "aav_pred_usd_m": aav,
                                  "years_class_pred": years}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture
def repo(tmp_path):
    rng = np.random.default_rng(3)
    (tmp_path / "data/processed").mkdir(parents=True)
    (tmp_path / "results").mkdir()
    features = {g: _features(g, rng) for g in ft.GROUPS}
    for g, f in features.items():
        f.to_csv(tmp_path / "data/processed" / f"contracts_features_{g}.csv", index=False)
    preds = {"good": _predictions(features, "good", rng, exact=True), "noisy": _predictions(features, "noisy", rng)}
    for m, p in preds.items():
        p.sample(frac=1, random_state=0).to_csv(tmp_path / "results" / f"test_predictions_{m}.csv", index=False)
    return tmp_path, features, preds


def test_scores_every_model_and_group_with_headline_first(repo):
    root, features, _ = repo
    out = ft.main(root, ["good", "noisy"], n_boot=50)
    assert list(out.columns) == ft.COLUMNS
    assert (root / "results/test_metrics.csv").exists()
    assert len(out) == 2 * 2 * len(ft.METRICS)
    for (m, g), part in out.groupby(["model", "group"], sort=False):
        assert list(part["metric"]) == ft.METRICS and list(part["metric"][:2]) == ["mae_usd_m", "r2_log"]
        assert part["n_test"].iloc[0] == (features[g]["offseason"] >= 2024).sum()
        assert part["n_fit"].iloc[0] == (features[g]["offseason"] <= 2023).sum()
    assert (out["ci_low"] <= out["ci_high"]).all()


def test_perfect_predictions_score_perfectly_despite_shuffled_rows(repo):
    root, _, _ = repo
    out = ft.main(root, ["good", "noisy"], n_boot=50).set_index(["model", "group", "metric"])
    for g in ft.GROUPS:
        assert out.loc[("good", g, "mae_usd_m"), "value"] == pytest.approx(0)
        assert out.loc[("good", g, "r2_log"), "value"] == pytest.approx(1)
        assert out.loc[("good", g, "years_bucket_accuracy"), "value"] == pytest.approx(1)
        assert out.loc[("good", g, "mae_usd_m"), "share_better_than_naive"] == 1.0


def test_same_seed_same_output_and_same_naive_for_every_model(repo, tmp_path_factory):
    root, _, _ = repo
    a = ft.main(root, ["good", "noisy"], n_boot=40)
    (root / "results/test_metrics.csv").unlink()
    b = ft.main(root, ["good", "noisy"], n_boot=40)
    pd.testing.assert_frame_equal(a, b)
    naive = a.pivot_table(index=["group", "metric"], columns="model", values="naive")
    assert np.allclose(naive["good"], naive["noisy"])  # one baseline, shared resamples


def test_refuses_to_run_twice(repo):
    root, _, _ = repo
    ft.main(root, ["good", "noisy"], n_boot=10)
    with pytest.raises(FileExistsError):
        ft.main(root, ["good", "noisy"], n_boot=10)


def test_missing_file_stops_before_writing(repo):
    root, _, _ = repo
    with pytest.raises(FileNotFoundError):
        ft.main(root, ["good", "absent"], n_boot=10)
    assert not (root / "results/test_metrics.csv").exists()


@pytest.mark.parametrize("break_it", ["drop_row", "duplicate_row", "wrong_model", "bad_class", "wrong_columns"])
def test_bad_prediction_files_are_rejected(repo, break_it):
    root, _, preds = repo
    p = preds["noisy"].copy()
    if break_it == "drop_row":
        p = p.iloc[1:]
    elif break_it == "duplicate_row":
        p = pd.concat([p, p.iloc[:1]])
    elif break_it == "wrong_model":
        p["model"] = "good"
    elif break_it == "bad_class":
        p.loc[p.index[0], "years_class_pred"] = 5
    else:
        p = p.rename(columns={"aav_pred_usd_m": "aav"})
    p.to_csv(root / "results/test_predictions_noisy.csv", index=False)
    with pytest.raises(ValueError):
        ft.main(root, ["good", "noisy"], n_boot=10)
    assert not (root / "results/test_metrics.csv").exists()


def test_default_models_and_real_files_are_not_touched_by_tests():
    assert ft.MODELS == ["linear", "boosted_tree", "nn"]
    assert not (ft.ROOT / "results/test_metrics.csv").exists()  # the real run has not happened
