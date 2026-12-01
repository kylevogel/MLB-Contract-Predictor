"""Bootstrap ranges and the naive baseline for the neural network on validation.

Retrains the tuned network (results/nn_best_settings.json, seeds 0-4, no retuning) and compares it with the
same naive baseline as the boosted trees (boosted_tree_uncertainty.naive_predictions). The network's value
for a metric is the mean over its seeds, as in results/nn_val_metrics.csv; each bootstrap resample is scored
the same way, so the ranges reflect which validation contracts were drawn, not seed-to-seed noise.
The resamples (1,000, seed 0) are the ones used for the trees. Validation only: 2024-2025 is never loaded.

Usage: python src/nn_uncertainty.py   -> results/nn_val_uncertainty.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import boosted_tree as bt
import boosted_tree_uncertainty as bu
from nn_data import load_group
from train_nn import predict_val, train

ROOT = Path(__file__).parents[1]
SEEDS = range(5)
COLUMNS = [c.replace("boosted_tree", "nn").replace("trees", "nn") for c in bu.COLUMNS]


def seed_predictions(group: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """(AAV in $M, length class) on validation for each seed of the tuned network."""
    best = json.loads((ROOT / "results/nn_best_settings.json").read_text())[group]
    settings = {**best, "hidden": tuple(best["hidden"])}
    data = load_group(group)
    return [predict_val(train(data, seed=s, **settings)[0], data) for s in SEEDS]


def mean_metrics(aav_true, years_true, preds, idx) -> dict[str, float]:
    """Each metric on the rows `idx`, averaged over the seeds."""
    per_seed = [bu.all_metrics(aav_true[idx], years_true[idx], aav[idx], bucket[idx]) for aav, bucket in preds]
    return pd.DataFrame(per_seed).mean().to_dict()


def bootstrap_compare(aav_true, years_true, preds, naive, group: str,
                      n_boot: int = bu.N_BOOT, seed: int = bu.SEED) -> pd.DataFrame:
    """Point values, 95% ranges and paired differences (network minus naive); one row per metric."""
    aav_true, years_true = np.asarray(aav_true, float), np.asarray(years_true, float)
    everyone = np.arange(len(aav_true))
    rng = np.random.default_rng(seed)
    draws = [rng.integers(0, len(aav_true), len(aav_true)) for _ in range(n_boot)]
    boot_m = pd.DataFrame([mean_metrics(aav_true, years_true, preds, i) for i in draws])
    boot_n = pd.DataFrame([mean_metrics(aav_true, years_true, [naive], i) for i in draws])
    point_m = mean_metrics(aav_true, years_true, preds, everyone)
    point_n = mean_metrics(aav_true, years_true, [naive], everyone)
    rows = []
    for k in bu.METRICS:
        diff = boot_m[k] - boot_n[k]
        better = diff > 0 if bu.HIGHER_IS_BETTER[k] else diff < 0
        values = [group, k, bu.HIGHER_IS_BETTER[k]]
        for point, boot in ((point_m[k], boot_m[k]), (point_n[k], boot_n[k]), (point_m[k] - point_n[k], diff)):
            values += [point, boot.quantile(0.025), boot.quantile(0.975)]
        rows.append(values + [float(better.mean())])
    return pd.DataFrame(rows, columns=COLUMNS)


def run_group(group: str) -> pd.DataFrame:
    parts = bt.load_group(group)  # train and validation only
    val = parts["val"]
    naive = bu.naive_predictions(parts["train"], val, group)
    return bootstrap_compare(val["aav_nominal"], val["years_new"], seed_predictions(group), naive, group)


def main() -> None:
    out = pd.concat([run_group(g) for g in bt.GROUPS], ignore_index=True)
    path = ROOT / "results/nn_val_uncertainty.csv"
    out.to_csv(path, index=False)
    print(out[["group", "metric", "nn", "nn_ci_low", "nn_ci_high", "naive", "share_nn_better"]]
          .round(3).to_string(index=False))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
