"""Score the one-time test predictions (D-22, issue #88).

Reads results/test_predictions_<model>.csv for every model in MODELS (written once by each model's
--final mode), checks them, and scores them against the 2024-2025 contracts in
data/processed/contracts_features_<group>.csv. Hitters and pitchers are scored separately (D-09).

For each model, group and D-19 metric: the value and a bootstrap 95% range (N_BOOT resamples of the
test contracts, seed SEED, the same resamples for every model), plus the naive baseline (contract type x
position-bucket medians from 2014-2023, as in #64) on the same rows, the range of the difference from
naive, and the share of resamples in which the model beats naive. MAE ($M) and R² on log AAV come first
(D-22). No model is ranked or chosen here.

This is the ONLY script that reads the test-set targets, and it runs ONCE: it refuses to start if
results/test_metrics.csv exists, and it checks every prediction file before writing anything.

Usage: python src/final_test.py   -> results/test_metrics.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

import boosted_tree as bt
import boosted_tree_uncertainty as bu
from splits import split_by_group

ROOT = Path(__file__).parents[1]
MODELS = ["linear", "boosted_tree", "nn", "rnn"]  # rnn: the GRU, added before any test result was seen (D-24)
GROUPS = bt.GROUPS  # {"hitters": "hitter", "pitchers": "pitcher"}
PREDICTION_COLUMNS = ["model", "group", "row_id", "aav_pred_usd_m", "years_class_pred"]
N_BOOT = bu.N_BOOT
SEED = bu.SEED
# Headline metrics first (D-22), then the rest of D-19.
METRICS = ["mae_usd_m", "r2_log", "mae_log", "within_5pct", "within_10pct",
           "years_balanced_accuracy", "years_bucket_accuracy", "years_mae"]
COLUMNS = ["model", "group", "n_fit", "n_test", "metric", "headline", "higher_is_better",
           "value", "ci_low", "ci_high", "naive", "naive_ci_low", "naive_ci_high",
           "difference", "difference_ci_low", "difference_ci_high", "share_better_than_naive"]


def load_group(root: Path, group: str) -> dict[str, pd.DataFrame]:
    """2014-2023 rows (fit, for the naive baseline) and the 2024-2025 test rows, indexed by row_id."""
    df = pd.read_csv(root / "data/processed" / f"contracts_features_{group}.csv")
    parts = split_by_group(df, GROUPS[group])
    return {"fit": pd.concat([parts["train"], parts["val"]]), "test": parts["test"]}


def load_predictions(root: Path, model: str) -> pd.DataFrame:
    """One model's prediction file, checked for format (row sets are checked per group in check_group)."""
    path = root / "results" / f"test_predictions_{model}.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}: run that model's --final mode first")
    pred = pd.read_csv(path)
    if list(pred.columns) != PREDICTION_COLUMNS:
        raise ValueError(f"{path.name}: columns {list(pred.columns)}, expected {PREDICTION_COLUMNS}")
    if set(pred["model"]) != {model}:
        raise ValueError(f"{path.name}: model column is {sorted(set(pred['model']))}, expected {model!r}")
    if pred.isna().any().any() or (pred["aav_pred_usd_m"] <= 0).any() or ~pred["years_class_pred"].isin(range(5)).all():
        raise ValueError(f"{path.name}: missing values, non-positive AAV or a length class outside 0-4")
    return pred


def check_group(pred: pd.DataFrame, model: str, group: str, test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Predictions for one group, aligned to the test rows; row_ids must be exactly the test rows."""
    p = pred[pred["group"] == group]
    if p["row_id"].duplicated().any() or set(p["row_id"]) != set(test.index):
        raise ValueError(f"{model}/{group}: row_ids are not exactly the {len(test)} 2024-2025 rows")
    p = p.set_index("row_id").loc[test.index]
    return p["aav_pred_usd_m"].to_numpy(float), p["years_class_pred"].to_numpy(int)


def score_group(group: str, fit: pd.DataFrame, test: pd.DataFrame, preds: dict[str, tuple],
                n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Rows of `COLUMNS` for every model in `preds` on one group, with shared bootstrap resamples."""
    aav, years = test["aav_nominal"].to_numpy(float), test["years_new"].to_numpy(float)
    naive = bu.naive_predictions(fit, test, group)
    everyone = {**preds, "naive": naive}
    point = {m: bu.all_metrics(aav, years, *p) for m, p in everyone.items()}
    rng = np.random.default_rng(seed)
    boot = {m: [] for m in everyone}
    for _ in range(n_boot):
        i = rng.integers(0, len(aav), len(aav))
        for m, (a, b) in everyone.items():
            boot[m].append(bu.all_metrics(aav[i], years[i], a[i], b[i]))
    boot = {m: pd.DataFrame(rows) for m, rows in boot.items()}
    rows = []
    for m in preds:
        for k in METRICS:
            higher = bu.HIGHER_IS_BETTER[k]
            diff = boot[m][k] - boot["naive"][k]
            rows.append({"model": m, "group": group, "n_fit": len(fit), "n_test": len(test), "metric": k,
                         "headline": k in ("mae_usd_m", "r2_log"), "higher_is_better": higher,
                         "value": point[m][k], "ci_low": boot[m][k].quantile(0.025),
                         "ci_high": boot[m][k].quantile(0.975), "naive": point["naive"][k],
                         "naive_ci_low": boot["naive"][k].quantile(0.025),
                         "naive_ci_high": boot["naive"][k].quantile(0.975),
                         "difference": point[m][k] - point["naive"][k],
                         "difference_ci_low": diff.quantile(0.025), "difference_ci_high": diff.quantile(0.975),
                         "share_better_than_naive": float((diff > 0 if higher else diff < 0).mean())})
    return pd.DataFrame(rows, columns=COLUMNS)


def main(root: Path = ROOT, models: list[str] = MODELS, n_boot: int = N_BOOT) -> pd.DataFrame:
    out = root / "results/test_metrics.csv"
    if out.exists():
        raise FileExistsError(f"{out} already exists: the test set is scored once (D-22)")
    predictions = {m: load_predictions(root, m) for m in models}  # every file checked before scoring
    data = {g: load_group(root, g) for g in GROUPS}
    aligned = {g: {m: check_group(predictions[m], m, g, data[g]["test"]) for m in models} for g in GROUPS}
    result = pd.concat([score_group(g, data[g]["fit"], data[g]["test"], aligned[g], n_boot) for g in GROUPS],
                       ignore_index=True)
    result.to_csv(out, index=False)
    head = result[result["headline"]].assign(
        shown=lambda r: r.apply(lambda x: f"{x.value:.3f} [{x.ci_low:.3f}, {x.ci_high:.3f}]", axis=1))
    print(head.pivot_table(index=["group", "model"], columns="metric", values="shown", aggfunc="first").to_string())
    print(f"wrote {out}")
    return result


if __name__ == "__main__":
    main()
