"""Tune the GRU on validation and compare it with the other models (#81). Validation only.

Kyle's tuning rule for the network (tune_nn.py, #32), with the same budget: 48 settings (sequence length 3/4/5 x GRU
size 16/32 x dropout 0.1/0.3 x weight decay 1e-4/1e-3 x length-loss weight 0.5/1.0) on 3 seeds each; the 3 best by
mean validation log-AAV MAE are rerun on 5 seeds, and among those within TIE_TOL of the best, the best balanced
length accuracy is chosen. Not part of the selection, for the write-up:
- the best setting for each sequence length, rerun on 5 seeds (GRU-3 vs the network: same seasons, in order;
  GRU-4 / GRU-5: more history),
- the chosen setting without PA / IP (how much playing time alone adds),
- the naive baseline and bootstrap ranges for the chosen GRU (nn_uncertainty.bootstrap_compare, same resamples).
The 2024-2025 test classes are never loaded.

Writes results/rnn_tuning_<group>.csv, rnn_best_settings.json, rnn_val_metrics.csv, rnn_comparison.csv,
rnn_val_uncertainty.csv, and appends the rnn v1 rows to model_history.csv (once).
Usage: python src/tune_rnn.py   (about 30-40 minutes on CPU)
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import boosted_tree as bt
import boosted_tree_uncertainty as bu
import nn_uncertainty as nu
from rnn_data import load_group
from train_rnn import predict_val, train
from train_nn import evaluate

ROOT = Path(__file__).parents[1]
GRID = {"seq_len": [3, 4, 5], "gru_hidden": [16, 32], "dropout": [0.1, 0.3], "weight_decay": [1e-4, 1e-3],
        "years_weight": [0.5, 1.0]}
TIE_TOL = 0.005
KEEP = ["mae_usd_m", "mae_log", "r2_log", "years_bucket_accuracy", "years_balanced_accuracy", "years_mae"]
SHARED = ["within_5pct", "within_10pct", *KEEP]


def settings_grid() -> list[dict]:
    return [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]


def seed_runs(group: str, s: dict, n_seeds: int, playing_time: bool = True, cache: dict | None = None):
    """Train one setting on seeds 0..n-1; returns (data, per-seed metrics, per-seed validation predictions)."""
    cache = {} if cache is None else cache
    key = (s["seq_len"], playing_time)
    if key not in cache:
        cache[key] = load_group(group, s["seq_len"], playing_time)
    data = cache[key]
    kw = {k: v for k, v in s.items() if k != "seq_len"}
    rows, preds = [], []
    for seed in range(n_seeds):
        model, _ = train(data, seed=seed, **kw)
        pred = predict_val(model, data)
        preds.append(pred)
        rows.append(evaluate(data.base, *pred))
    return data, pd.DataFrame(rows), preds


def summary(s: dict, per_seed: pd.DataFrame, **extra) -> dict:
    return {**s, **extra, "n_seeds": len(per_seed), **{m: float(per_seed[m].mean()) for m in SHARED},
            **{f"{m}_std": float(per_seed[m].std(ddof=0)) for m in ("mae_usd_m", "r2_log", "years_balanced_accuracy")}}


def setting(row) -> dict:
    """The GRID keys of a results row, with integer sizes."""
    return {k: (int(row[k]) if k in ("seq_len", "gru_hidden") else float(row[k])) for k in GRID}


def pick_best(final: pd.DataFrame, tol: float = TIE_TOL) -> dict:
    """Kyle's rule: best balanced length accuracy among settings within `tol` of the lowest mean log-AAV MAE."""
    tied = final[final["mae_log"] <= final["mae_log"].min() + tol]
    return setting(tied.sort_values(["years_balanced_accuracy", "mae_log"], ascending=[False, True]).iloc[0])


def tune_group(group: str) -> dict:
    cache: dict = {}
    grid = pd.DataFrame([summary(s, seed_runs(group, s, 3, cache=cache)[1]) for s in settings_grid()])
    grid = grid.assign(group=group, stage="grid").sort_values("mae_log")
    top3 = [setting(r) for _, r in grid.head(3).iterrows()]
    final = pd.DataFrame([summary(s, seed_runs(group, s, 5, cache=cache)[1]) for s in top3]).assign(stage="final")
    best = pick_best(final)
    data, per_seed, preds = seed_runs(group, best, 5, cache=cache)
    rows = [summary(best, per_seed, variant="chosen")]
    for n in GRID["seq_len"]:  # best grid setting for each sequence length, on 5 seeds
        s = setting(grid[grid.seq_len == n].iloc[0])  # grid is sorted by mae_log
        rows.append(summary(s, seed_runs(group, s, 5, cache=cache)[1], variant=f"gru_{n}"))
    rows.append(summary(best, seed_runs(group, best, 5, playing_time=False, cache=cache)[1], variant="no_pa_ip"))
    parts = bt.load_group(group)  # train and validation only
    naive = bu.naive_predictions(parts["train"], parts["val"], group)
    val = data.base.meta_val
    unc = nu.bootstrap_compare(val["aav_nominal"], val["years_new"], preds, naive, group)
    unc.columns = [c.replace("nn", "rnn") for c in unc.columns]
    return {"grid": pd.concat([grid, final.assign(group=group)], ignore_index=True), "best": best,
            "variants": pd.DataFrame(rows).assign(group=group), "uncertainty": unc,
            "chosen": rows[0], "n_train": len(data.base.X_train), "n_val": len(data.base.X_val)}


def comparison(variants: pd.DataFrame) -> pd.DataFrame:
    """GRU variants next to linear, boosted trees and the network (validation, from their results files)."""
    cols = ["group", "model", "r2_log", "mae_usd_m", "years_balanced_accuracy", "years_mae"]
    others = [pd.read_csv(ROOT / f"results/{m}_val_metrics.csv") for m in ("linear", "boosted_tree", "nn")]
    gru = variants.assign(model="rnn_" + variants["variant"])
    return pd.concat([*(o[cols] for o in others), gru[cols]], ignore_index=True).sort_values(["group", "model"])


def history_rows(out: dict, group: str) -> dict:
    c = out["chosen"]
    desc = (f"GRU over the last {c['seq_len']} seasons in order + network's non-stat inputs; Kyle's training setup and "
            f"tuning rule (48 settings); validation-only experiment, not in the D-22 test run")
    return {"model": "rnn", "version": 1, "pr": "#81", "decisions": "D-19, D-22", "description": desc, "group": group,
            "n_train": out["n_train"], "n_val": out["n_val"], **{m: round(c[m], 4) for m in SHARED}}


def main() -> None:
    torch.set_num_threads(1)
    res = ROOT / "results"
    outs = {g: tune_group(g) for g in bt.GROUPS}
    for g, o in outs.items():
        o["grid"].to_csv(res / f"rnn_tuning_{g}.csv", index=False)
    (res / "rnn_best_settings.json").write_text(json.dumps({g: o["best"] for g, o in outs.items()}, indent=2))
    pd.DataFrame([{"model": "rnn", "group": g, "n_train": o["n_train"], "n_val": o["n_val"],
                   **{k: v for k, v in o["chosen"].items() if k != "variant"}} for g, o in outs.items()]
                 ).to_csv(res / "rnn_val_metrics.csv", index=False)
    comp = comparison(pd.concat([o["variants"] for o in outs.values()], ignore_index=True))
    comp.to_csv(res / "rnn_comparison.csv", index=False)
    pd.concat([o["uncertainty"] for o in outs.values()], ignore_index=True).to_csv(res / "rnn_val_uncertainty.csv",
                                                                                  index=False)
    hist = pd.read_csv(res / "model_history.csv")
    if not ((hist.model == "rnn") & (hist.version == 1)).any():
        pd.concat([hist, pd.DataFrame([history_rows(o, g) for g, o in outs.items()])], ignore_index=True
                  ).to_csv(res / "model_history.csv", index=False)
    print(comp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
