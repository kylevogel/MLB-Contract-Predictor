"""Make the figures in this folder from committed data and validation results.

Reads only files in data/processed and results/. Validation figures use 2022-2023; the data figure counts contracts
per offseason and uses no targets. The two test figures are made only once results/test_metrics.csv exists
(written by src/final_test.py). Nothing is fit or scored here.

Usage: python figures/make_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parents[1]
TEST_METRICS = ROOT / "results/test_metrics.csv"
GROUPS = ("hitters", "pitchers")
MODELS = [("Linear", "linear_val_uncertainty.csv", "linear"),
          ("Boosted trees", "boosted_tree_val_uncertainty.csv", "boosted_tree"),
          ("Neural network", "nn_val_uncertainty.csv", "nn")]
# The GRU (D-23) is always in the validation figures, and in the test figures when test_metrics.csv has rows for it.
GRU = ("RNN (GRU)", "rnn")
VAL_MODELS = MODELS + [(GRU[0], "rnn_val_uncertainty.csv", GRU[1])]
BLUE, ORANGE, AQUA, GRAY, INK = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919"
SPLIT_COLORS = {"Train (2014-2021)": BLUE, "Validation (2022-2023)": ORANGE, "Test (2024-2025)": AQUA}


def _clean(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)


def data_split(out: Path) -> None:
    """Contracts per offseason, colored by split."""
    counts = pd.read_csv(ROOT / "data/processed/contracts.csv")["offseason"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for (label, color), (lo, hi) in zip(SPLIT_COLORS.items(), [(2014, 2021), (2022, 2023), (2024, 2025)]):
        part = counts.loc[lo:hi]
        bars = ax.bar(part.index, part.values, color=color, width=0.75, label=label)
        ax.bar_label(bars, padding=2, fontsize=8, color=INK)
    ax.set_xticks(counts.index)
    ax.set_ylabel("Contracts")
    ax.set_title(f"{counts.sum():,} contracts, split by offseason", loc="left", color=INK)
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.grid(axis="y", alpha=0.25)
    _clean(ax)
    fig.savefig(out / "data_split.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def model_ranges(metric: str) -> pd.DataFrame:
    """Value and 95% bootstrap range for each model and the naive baseline, per group."""
    rows = []
    for name, file, column in VAL_MODELS:
        table = pd.read_csv(ROOT / "results" / file).set_index(["group", "metric"])
        for group in GROUPS:
            r = table.loc[(group, metric)]
            rows.append((group, name, r[column], r[f"{column}_ci_low"], r[f"{column}_ci_high"]))
            if name == VAL_MODELS[-1][0]:
                rows.append((group, "Naive guess", r["naive"], r["naive_ci_low"], r["naive_ci_high"]))
    return pd.DataFrame(rows, columns=["group", "model", "value", "low", "high"])


def test_ranges(metric: str, source: Path) -> pd.DataFrame:
    """Same shape as model_ranges, from the long table written by src/final_test.py."""
    table = pd.read_csv(source).set_index(["model", "group", "metric"])
    models = [(name, key) for name, _, key in MODELS]
    if GRU[1] in table.index.get_level_values("model"):
        models.append(GRU)
    rows = []
    for name, key in models:
        for group in GROUPS:
            r = table.loc[(key, group, metric)]
            rows.append((group, name, r["value"], r["ci_low"], r["ci_high"]))
            if key == models[-1][1]:
                rows.append((group, "Naive guess", r["naive"], r["naive_ci_low"], r["naive_ci_high"]))
    return pd.DataFrame(rows, columns=["group", "model", "value", "low", "high"])


def comparison(metrics: list[tuple[str, str]], title: str, path: Path, ranges=model_ranges) -> None:
    """Dot-and-range chart: one row of panels per group, one column per metric."""
    fig, axes = plt.subplots(len(GROUPS), len(metrics), figsize=(10, 5.2), sharey=True, sharex="col")
    for col, (metric, label) in enumerate(metrics):
        table = ranges(metric)
        for row, group in enumerate(GROUPS):
            ax = axes[row, col]
            part = table[table.group == group]
            for y, r in enumerate(part.itertuples()):
                color = GRAY if r.model == "Naive guess" else BLUE
                ax.plot([r.low, r.high], [y, y], color=color, lw=2)
                ax.plot(r.value, y, "o", color=color, ms=8)
                ax.annotate(f"{r.value:.2f}", (r.value, y), xytext=(0, 7), textcoords="offset points",
                            ha="center", fontsize=8, color=INK)
            ax.set_yticks(range(len(part)), part.model)
            ax.set_ylim(len(part) - 0.4, -0.6)
            ax.set_title(f"{group.title()}: {label}", loc="left", fontsize=10, color=INK)
            ax.grid(axis="x", alpha=0.25)
            _clean(ax)
    fig.suptitle(title, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


AAV_PANELS = [("r2_log", "R² on log AAV (higher is better)"), ("mae_usd_m", "AAV error, $M (lower is better)")]
LENGTH_PANELS = [("years_balanced_accuracy", "balanced accuracy (higher is better)"),
                 ("years_mae", "error in years (lower is better)")]


def main(out: Path = Path(__file__).parent, test_metrics: Path = TEST_METRICS) -> None:
    data_split(out)
    comparison(AAV_PANELS, "Salary prediction on validation, 2022-2023, with 95% bootstrap ranges",
               out / "validation_aav.png")
    comparison(LENGTH_PANELS, "Contract length on validation, 2022-2023, with 95% bootstrap ranges",
               out / "validation_length.png")
    if test_metrics.exists():
        from functools import partial
        ranges = partial(test_ranges, source=test_metrics)
        comparison(AAV_PANELS, "Salary prediction on the test set, 2024-2025, with 95% bootstrap ranges",
                   out / "test_aav.png", ranges)
        comparison(LENGTH_PANELS, "Contract length on the test set, 2024-2025, with 95% bootstrap ranges",
                   out / "test_length.png", ranges)


if __name__ == "__main__":
    main()
