"""Boosted-tree baseline for nominal AAV and contract length (issues #23, #36, #45; D-18, D-19).

Hitters and pitchers are modelled separately. For each group:
- AAV: HistGradientBoostingRegressor on log(AAV share of the CBT threshold) (D-19a). Predicted log
  shares are capped at the largest training log share for the group (D-19b), converted back to $M
  with salary_scale.from_share, and scored on nominal $M with metrics.report().
- Length: HistGradientBoostingClassifier (class_weight="balanced") on metrics.years_bucket classes
  1 / 2 / 3 / 4-5 / 6+ (D-19c), scored with metrics.years_class_report and a midpoint years_mae.

Settings come from a fixed grid per model version (GRIDS), chosen on validation (2022-2023): AAV by lowest mae_log, length by
highest years_balanced_accuracy. Every model is fit on train (2014-2021) only. The test classes
(2024-2025) are never loaded here.

Usage:
    python src/boosted_tree.py               # latest version -> results/boosted_tree_val_metrics.csv
    python src/boosted_tree.py --version 3   # earlier version -> results/boosted_tree_v3_val_metrics.csv
    python src/boosted_tree.py --final       # ONE-TIME test run (D-22): fit 2014-2023 with the chosen settings,
                                             # predict 2024-2025 -> results/test_predictions_boosted_tree.csv
                                             # (no scoring here; src/final_test.py scores it)
Versions are kept, never replaced (AGENTS.md); every version is in results/model_history.csv.
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from metrics import report, years_bucket, years_class_report
from salary_scale import from_share, to_share
from splits import split_by_group

ROOT = Path(__file__).parents[1]
GROUPS = {"hitters": "hitter", "pitchers": "pitcher"}

# Shared input list (D-18). service_years_at_signing is not used: it is blank in every row.
COMMON = ["age_at_signing", "contract_type", "position_bucket", "seasons_in_window",
          "won_mvp", "won_cy_young", "won_gold_glove", "won_silver_slugger",
          "has_prev_contract", "prev_contract_type", "prev_contract_years",
          "prev_contract_aav", "years_since_prev_contract"]
STATS = {"hitters": ["war_3yr", "r_3yr", "ba_3yr", "ops_plus_3yr"],
         "pitchers": ["war_3yr", "era_plus_3yr", "fip_3yr", "whip_3yr"]}
FEATURES = {g: COMMON + STATS[g] for g in GROUPS}
CATEGORICAL = ["contract_type", "position_bucket", "prev_contract_type"]
# Position bucket from the first listed position (D-18). Pitchers: SP, everything else RP.
HITTER_BUCKET = {"C": "C", "1B": "IF", "2B": "IF", "3B": "IF", "SS": "IF",
                 "LF": "OF", "CF": "OF", "RF": "OF", "OF": "OF", "DH": "DH"}

# Terms of the new contract, the signing team, and identifiers: never features.
EXCLUDED = {"years_new", "total_value_nominal", "aav_nominal", "aav_adjusted", "deferred_amount_m",
            "aav_adjusted_method", "at_league_minimum", "has_opt_out", "has_deferral",
            "has_incentives", "team", "is_resign", "player_name", "mlb_id", "fg_id", "bbref_id",
            "source_url", "notes", "signing_date", "offseason", "prev_team"}

# One grid per model version. v3 (#37): D-19. v4 (#45): adds learning_rate 0.01 (v3 picked 0.03, the edge).
GRIDS = {
    3: {"learning_rate": [0.03, 0.05, 0.1], "max_depth": [2, 3, 4], "max_iter": [300, 600]},
    4: {"learning_rate": [0.01, 0.03, 0.05, 0.1], "max_depth": [2, 3, 4], "max_iter": [300, 600]},
}
LATEST = max(GRIDS)
GRID = GRIDS[LATEST]
SEED = 0
# Class midpoints in years for 1 / 2 / 3 / 4-5 / 6+, as the network uses (D-18).
YEAR_BUCKET_MIDPOINTS = np.array([1.0, 2.0, 3.0, 4.5, 7.0])
METRIC_COLUMNS = ["within_5pct", "within_10pct", "mae_usd_m", "mae_log", "r2_log",
                  "years_bucket_accuracy", "years_balanced_accuracy", "years_mae"]
SETTING_COLUMNS = [f"{t}_{k}" for t in ("aav", "years") for k in GRID]
RESULT_COLUMNS = ["model", "group", "n_train", "n_val", *METRIC_COLUMNS, *SETTING_COLUMNS]


def load_group(group: str) -> dict[str, pd.DataFrame]:
    """Train and validation rows for one group. Test rows are dropped before anything is returned."""
    df = pd.read_csv(ROOT / "data/processed" / f"contracts_features_{group}.csv")
    parts = split_by_group(df, GROUPS[group])
    return {"train": parts["train"], "val": parts["val"]}


def position_bucket(position: str, group: str) -> str:
    """First listed position, grouped: hitters C / IF / OF / DH, pitchers SP / RP (D-18)."""
    first = str(position).split("/")[0].strip()
    if group == "pitchers":
        return "SP" if first == "SP" else "RP"
    if first not in HITTER_BUCKET:
        raise ValueError(f"unknown hitter position {position!r}")
    return HITTER_BUCKET[first]


def build_X(df: pd.DataFrame, group: str) -> pd.DataFrame:
    """Feature frame in a fixed column order; categoricals as pandas categories, NaN left as is."""
    df = df.assign(position_bucket=[position_bucket(p, group) for p in df["position"]])
    X = df[FEATURES[group]].copy()
    for col in X.columns:
        X[col] = X[col].astype("category") if col in CATEGORICAL else X[col].astype(float)
    return X


def align_categories(X_train: pd.DataFrame, X_other: pd.DataFrame) -> pd.DataFrame:
    """Give X_other the train categories (an unseen level becomes NaN)."""
    out = X_other.copy()
    for col in CATEGORICAL:
        out[col] = pd.Categorical(out[col], categories=X_train[col].cat.categories)
    return out


def log_share(df: pd.DataFrame) -> np.ndarray:
    """AAV target: log of nominal AAV as a share of the class's CBT threshold (D-19a)."""
    return np.log(to_share(df["aav_nominal"], df["offseason"]))


def fit_aav(X: pd.DataFrame, y_log_share: np.ndarray, **params) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(categorical_features="from_dtype", random_state=SEED, **params)
    return model.fit(X, y_log_share)


def predict_aav(model, X: pd.DataFrame, offseason, max_log_share: float) -> np.ndarray:
    """Predicted AAV in $M: log share capped at the training maximum (D-19b), then back to $M."""
    capped = np.minimum(model.predict(X), max_log_share)
    return from_share(np.exp(capped), offseason)


def fit_years(X: pd.DataFrame, years, **params) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(categorical_features="from_dtype", class_weight="balanced",
                                           random_state=SEED, **params)
    return model.fit(X, years_bucket(years))


def score_years(years_true, bucket_pred) -> dict[str, float]:
    """Class accuracy, balanced accuracy, and MAE of the predicted class midpoint in years."""
    bucket_pred = np.asarray(bucket_pred, dtype=int)
    mae = float(np.abs(YEAR_BUCKET_MIDPOINTS[bucket_pred] - np.asarray(years_true, float)).mean())
    return {**years_class_report(years_true, bucket_pred), "years_mae": mae}


def _grid(grid: dict):
    for values in product(*grid.values()):
        yield dict(zip(grid, values))


def tune(group: str, grid: dict | None = None) -> dict:
    """Pick settings from `grid` (default: latest) on validation for one group; one D-19 result row."""
    grid = GRID if grid is None else grid
    parts = load_group(group)
    train, val = parts["train"], parts["val"]
    X_tr = build_X(train, group)
    X_va = align_categories(X_tr, build_X(val, group))
    y_tr = log_share(train)
    cap = float(y_tr.max())

    aav = min(((p, report(val["aav_nominal"], predict_aav(fit_aav(X_tr, y_tr, **p), X_va,
                                                            val["offseason"], cap)))
               for p in _grid(grid)), key=lambda r: r[1]["mae_log"])
    years = max(((p, score_years(val["years_new"], fit_years(X_tr, train["years_new"], **p).predict(X_va)))
                 for p in _grid(grid)), key=lambda r: r[1]["years_balanced_accuracy"])

    return {"model": "boosted_tree", "group": group, "n_train": len(X_tr), "n_val": len(X_va),
            **aav[1], **years[1],
            **{f"aav_{k}": v for k, v in aav[0].items()},
            **{f"years_{k}": v for k, v in years[0].items()}}


def fit_predict(fit: pd.DataFrame, predict: pd.DataFrame, group: str, settings: pd.Series) -> pd.DataFrame:
    """Fit both models on `fit` with already-chosen settings; predictions for `predict` in the D-22 format.

    `row_id` is each row's position in contracts_features_<group>.csv. AAV is capped at the largest log share
    in `fit` (D-19b). Nothing is scored here.
    """
    p = {t: {"learning_rate": float(settings[f"{t}_learning_rate"]), "max_depth": int(settings[f"{t}_max_depth"]),
             "max_iter": int(settings[f"{t}_max_iter"])} for t in ("aav", "years")}
    X_fit = build_X(fit, group)
    X_pred = align_categories(X_fit, build_X(predict, group))
    y = log_share(fit)
    aav = predict_aav(fit_aav(X_fit, y, **p["aav"]), X_pred, predict["offseason"], float(y.max()))
    years = fit_years(X_fit, fit["years_new"], **p["years"]).predict(X_pred)
    return pd.DataFrame({"model": "boosted_tree", "group": group, "row_id": predict.index.to_numpy(),
                         "aav_pred_usd_m": aav, "years_class_pred": np.asarray(years, dtype=int)})


def load_final_group(group: str) -> dict[str, pd.DataFrame]:
    """FINAL RUN ONLY (D-22): 2014-2023 rows to fit and the 2024-2025 test rows to predict."""
    df = pd.read_csv(ROOT / "data/processed" / f"contracts_features_{group}.csv")
    parts = split_by_group(df, GROUPS[group])
    return {"fit": pd.concat([parts["train"], parts["val"]]), "test": parts["test"]}


def run_final() -> Path:
    """The one-time test run: refuses to overwrite earlier test predictions."""
    out = ROOT / "results/test_predictions_boosted_tree.csv"
    if out.exists():
        raise FileExistsError(f"{out} already exists: the test set is used once (D-22)")
    chosen = pd.read_csv(ROOT / "results/boosted_tree_val_metrics.csv").set_index("group")
    preds = []
    for g in GROUPS:
        parts = load_final_group(g)
        preds.append(fit_predict(parts["fit"], parts["test"], g, chosen.loc[g]))
    pd.concat(preds, ignore_index=True).to_csv(out, index=False)
    print(f"wrote {out}")
    return out


def results_path(version: int) -> Path:
    name = "boosted_tree_val_metrics.csv" if version == LATEST else f"boosted_tree_v{version}_val_metrics.csv"
    return ROOT / "results" / name


def main(version: int = LATEST) -> None:
    grid = GRID if version == LATEST else GRIDS[version]
    results = pd.DataFrame([tune(g, grid) for g in GROUPS])[RESULT_COLUMNS]
    out = results_path(version)
    out.parent.mkdir(exist_ok=True)
    results.to_csv(out, index=False)
    print(results.round(3).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", type=int, choices=sorted(GRIDS), default=LATEST)
    parser.add_argument("--final", action="store_true",
                        help="one-time test run (D-22): fit 2014-2023, predict 2024-2025, no scoring")
    args = parser.parse_args()
    run_final() if args.final else main(args.version)
