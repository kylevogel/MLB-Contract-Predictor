"""Bootstrap ranges and a naive baseline for the boosted trees on validation (issue #63).

Refits the latest boosted-tree models with the settings already chosen in
results/boosted_tree_val_metrics.csv (no retuning), so the predictions are the ones behind that file.
A naive baseline is scored on the same validation rows. It uses no performance stats:
- AAV: median training log share (D-19) for the contract's contract_type and position bucket (D-18).
- Length: most common training class for the same pair.
Unseen pairs fall back to the whole group's training median / most common class.

Each D-19 metric gets a bootstrap 95% range (validation rows resampled with replacement, the same
resamples for both models), plus the range of the difference (trees minus naive) and the share of
resamples in which the trees are better. Validation only: the 2024-2025 test classes are never loaded.

The metric functions take arrays of predictions, so another model can reuse them.

Usage: python src/boosted_tree_uncertainty.py   -> results/boosted_tree_val_uncertainty.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

import boosted_tree as bt
from metrics import report, years_bucket
from salary_scale import from_share

ROOT = Path(__file__).parents[1]
N_BOOT = 1000
SEED = 0
HIGHER_IS_BETTER = {"within_5pct": True, "within_10pct": True, "mae_usd_m": False, "mae_log": False,
                    "r2_log": True, "years_bucket_accuracy": True, "years_balanced_accuracy": True,
                    "years_mae": False}
METRICS = list(HIGHER_IS_BETTER)
COLUMNS = ["group", "metric", "higher_is_better",
           "boosted_tree", "boosted_tree_ci_low", "boosted_tree_ci_high",
           "naive", "naive_ci_low", "naive_ci_high",
           "difference", "difference_ci_low", "difference_ci_high", "share_trees_better"]


def all_metrics(aav_true, years_true, aav_pred, bucket_pred) -> dict[str, float]:
    """The D-19 validation metrics for one set of predictions."""
    return {**report(aav_true, aav_pred), **bt.score_years(years_true, bucket_pred)}


def naive_predictions(train: pd.DataFrame, val: pd.DataFrame, group: str) -> tuple[np.ndarray, np.ndarray]:
    """AAV ($M) and length class from the train median / mode for each contract type and position bucket."""
    def keyed(df):
        return df.assign(pos=[bt.position_bucket(p, group) for p in df["position"]],
                         log_share=bt.log_share(df), bucket=years_bucket(df["years_new"]))
    tr, va = keyed(train), keyed(val)
    keys = ["contract_type", "pos"]
    med = tr.groupby(keys)["log_share"].median()
    mode = tr.groupby(keys)["bucket"].agg(lambda s: s.value_counts().idxmax())
    fallback_med, fallback_mode = tr["log_share"].median(), tr["bucket"].value_counts().idxmax()
    pairs = list(zip(va["contract_type"], va["pos"]))
    log_share = np.array([med.get(k, fallback_med) for k in pairs])
    bucket = np.array([mode.get(k, fallback_mode) for k in pairs], dtype=int)
    return from_share(np.exp(log_share), va["offseason"]), bucket


def tree_predictions(train: pd.DataFrame, val: pd.DataFrame, group: str,
                     settings: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Refit the boosted trees with already-chosen settings; AAV ($M, capped) and length class."""
    X_tr = bt.build_X(train, group)
    X_va = bt.align_categories(X_tr, bt.build_X(val, group))
    y = bt.log_share(train)
    params = {t: {k: settings[f"{t}_{k}"] for k in ("learning_rate", "max_depth", "max_iter")}
              for t in ("aav", "years")}
    params = {t: {**p, "max_depth": int(p["max_depth"]), "max_iter": int(p["max_iter"])} for t, p in params.items()}
    aav = bt.predict_aav(bt.fit_aav(X_tr, y, **params["aav"]), X_va, val["offseason"], float(y.max()))
    bucket = bt.fit_years(X_tr, train["years_new"], **params["years"]).predict(X_va)
    return aav, np.asarray(bucket, dtype=int)


def bootstrap_compare(aav_true, years_true, model: tuple, naive: tuple, group: str,
                      n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Point values, 95% ranges and paired differences for every metric; one row per metric."""
    aav_true, years_true = np.asarray(aav_true, float), np.asarray(years_true, float)
    point_m = all_metrics(aav_true, years_true, *model)
    point_n = all_metrics(aav_true, years_true, *naive)
    rng = np.random.default_rng(seed)
    boot_m, boot_n = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(aav_true), len(aav_true))
        boot_m.append(all_metrics(aav_true[i], years_true[i], model[0][i], model[1][i]))
        boot_n.append(all_metrics(aav_true[i], years_true[i], naive[0][i], naive[1][i]))
    boot_m, boot_n = pd.DataFrame(boot_m), pd.DataFrame(boot_n)
    rows = []
    for k in METRICS:
        diff = boot_m[k] - boot_n[k]
        better = diff > 0 if HIGHER_IS_BETTER[k] else diff < 0
        rows.append({"group": group, "metric": k, "higher_is_better": HIGHER_IS_BETTER[k],
                     "boosted_tree": point_m[k], "boosted_tree_ci_low": boot_m[k].quantile(0.025),
                     "boosted_tree_ci_high": boot_m[k].quantile(0.975),
                     "naive": point_n[k], "naive_ci_low": boot_n[k].quantile(0.025),
                     "naive_ci_high": boot_n[k].quantile(0.975),
                     "difference": point_m[k] - point_n[k], "difference_ci_low": diff.quantile(0.025),
                     "difference_ci_high": diff.quantile(0.975), "share_trees_better": float(better.mean())})
    return pd.DataFrame(rows, columns=COLUMNS)


def run_group(group: str, settings: pd.Series, n_boot: int = N_BOOT) -> pd.DataFrame:
    parts = bt.load_group(group)  # train and validation only
    train, val = parts["train"], parts["val"]
    model = tree_predictions(train, val, group, settings)
    naive = naive_predictions(train, val, group)
    return bootstrap_compare(val["aav_nominal"], val["years_new"], model, naive, group, n_boot)


def main(n_boot: int = N_BOOT) -> pd.DataFrame:
    chosen = pd.read_csv(ROOT / "results/boosted_tree_val_metrics.csv").set_index("group")
    out = pd.concat([run_group(g, chosen.loc[g], n_boot) for g in bt.GROUPS], ignore_index=True)
    path = ROOT / "results/boosted_tree_val_uncertainty.csv"
    out.to_csv(path, index=False)
    show = out.assign(trees=out.apply(lambda r: f"{r.boosted_tree:.3f} [{r.boosted_tree_ci_low:.3f}, {r.boosted_tree_ci_high:.3f}]", axis=1),
                      naive_=out.apply(lambda r: f"{r.naive:.3f} [{r.naive_ci_low:.3f}, {r.naive_ci_high:.3f}]", axis=1))
    print(show[["group", "metric", "trees", "naive_", "share_trees_better"]].to_string(index=False))
    print(f"wrote {path}")
    return out


if __name__ == "__main__":
    main()
