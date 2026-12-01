"""Naive baseline and bootstrap ranges for the D-19 linear model on validation (issue #65).

Same check the boosted trees got in #64, reusing its functions unchanged:
- The D-19 linear model is refit with the existing code (`linear_model.fit_group_d19`, no new choices), so its
  predictions are the ones behind results/linear_val_metrics.csv.
- Naive baseline (`boosted_tree_uncertainty.naive_predictions`): no performance stats; AAV is the median training
  log share for the contract's contract_type and position bucket, length the most common training class.
- Bootstrap (`boosted_tree_uncertainty.bootstrap_compare`): 1,000 resamples of the validation rows (seed 0), the same
  resamples for both, giving each D-19 metric a 95% range and the share of resamples in which linear is better.
Its output columns are named for the trees, so they are renamed for linear here.
Validation only: the 2024-2025 test classes are dropped before anything is fit or scored.

Usage: python src/linear_uncertainty.py   -> results/linear_val_uncertainty.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

import boosted_tree_uncertainty as bu
import linear_model as lm

ROOT = Path(__file__).parents[1]
OUT = ROOT / "results/linear_val_uncertainty.csv"
RENAME = {"boosted_tree": "linear", "boosted_tree_ci_low": "linear_ci_low",
          "boosted_tree_ci_high": "linear_ci_high", "share_trees_better": "share_linear_better"}


def linear_predictions(train: pd.DataFrame, val: pd.DataFrame, group: str) -> tuple[np.ndarray, np.ndarray]:
    """Refit the D-19 linear model (alpha and C picked as in linear_model.py); AAV ($M, capped) and length class."""
    fit = lm.fit_group_d19(train, val, group)
    aav = lm.predict_aav_d19(fit["aav_model"], val, fit["cap"])
    bucket = fit["years_model"].predict(val[lm.feature_columns_d19(group)])
    return np.asarray(aav, float), np.asarray(bucket, dtype=int)


def run_group(df: pd.DataFrame, group: str, n_boot: int = bu.N_BOOT, seed: int = bu.SEED) -> pd.DataFrame:
    """One group's comparison; `group` is "hitter" or "pitcher" as in linear_model.py."""
    train, val = lm.train_val_d19(df, group)  # the test classes are dropped here
    model = linear_predictions(train, val, group)
    naive = bu.naive_predictions(train, val, f"{group}s")
    out = bu.bootstrap_compare(val["aav_nominal"], val["years_new"], model, naive, f"{group}s", n_boot, seed)
    return out.rename(columns=RENAME)


def main(data: dict[str, pd.DataFrame] | None = None, n_boot: int = bu.N_BOOT) -> pd.DataFrame:
    data = lm.load_data() if data is None else data
    out = pd.concat([run_group(data[g], g, n_boot) for g in lm.GROUPS], ignore_index=True)
    out.to_csv(OUT, index=False)
    show = out.assign(linear_=out.apply(lambda r: f"{r.linear:.3f} [{r.linear_ci_low:.3f}, {r.linear_ci_high:.3f}]",
                                        axis=1),
                      naive_=out.apply(lambda r: f"{r.naive:.3f} [{r.naive_ci_low:.3f}, {r.naive_ci_high:.3f}]",
                                       axis=1))
    print(show[["group", "metric", "linear_", "naive_", "share_linear_better"]].to_string(index=False))
    print(f"wrote {OUT.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    main()
