"""Make the figures in this folder from committed data and validation results.

Reads only files in data/processed and results/. Model figures use validation (2022-2023); the data figure
counts contracts per offseason and uses no targets. Nothing is fit and no test result is read.

Usage: python figures/make_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parents[1]
GROUPS = ("hitters", "pitchers")
MODELS = [("Linear", "linear_val_uncertainty.csv", "linear"),
          ("Boosted trees", "boosted_tree_val_uncertainty.csv", "boosted_tree"),
          ("Neural network", "nn_val_uncertainty.csv", "nn")]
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
    for name, file, column in MODELS:
        table = pd.read_csv(ROOT / "results" / file).set_index(["group", "metric"])
        for group in GROUPS:
            r = table.loc[(group, metric)]
            rows.append((group, name, r[column], r[f"{column}_ci_low"], r[f"{column}_ci_high"]))
            if name == MODELS[-1][0]:
                rows.append((group, "Naive guess", r["naive"], r["naive_ci_low"], r["naive_ci_high"]))
    return pd.DataFrame(rows, columns=["group", "model", "value", "low", "high"])


def comparison(metrics: list[tuple[str, str]], title: str, path: Path) -> None:
    """Dot-and-range chart: one row of panels per group, one column per metric."""
    fig, axes = plt.subplots(len(GROUPS), len(metrics), figsize=(10, 5.2), sharey=True, sharex="col")
    for col, (metric, label) in enumerate(metrics):
        table = model_ranges(metric)
        for row, group in enumerate(GROUPS):
            ax = axes[row, col]
            for y, r in enumerate(table[table.group == group].itertuples()):
                color = GRAY if r.model == "Naive guess" else BLUE
                ax.plot([r.low, r.high], [y, y], color=color, lw=2)
                ax.plot(r.value, y, "o", color=color, ms=8)
                ax.annotate(f"{r.value:.2f}", (r.value, y), xytext=(0, 7), textcoords="offset points",
                            ha="center", fontsize=8, color=INK)
            ax.set_yticks(range(4), [m[0] for m in MODELS] + ["Naive guess"])
            ax.set_ylim(3.6, -0.6)
            ax.set_title(f"{group.title()}: {label}", loc="left", fontsize=10, color=INK)
            ax.grid(axis="x", alpha=0.25)
            _clean(ax)
    fig.suptitle(title, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main(out: Path = Path(__file__).parent) -> None:
    data_split(out)
    comparison([("r2_log", "R² on log AAV (higher is better)"), ("mae_usd_m", "AAV error, $M (lower is better)")],
               "Salary prediction on validation, 2022-2023, with 95% bootstrap ranges", out / "validation_aav.png")
    comparison([("years_balanced_accuracy", "balanced accuracy (higher is better)"),
                ("years_mae", "error in years (lower is better)")],
               "Contract length on validation, 2022-2023, with 95% bootstrap ranges", out / "validation_length.png")


if __name__ == "__main__":
    main()
