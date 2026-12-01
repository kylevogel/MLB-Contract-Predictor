"""Train and score the GRU on validation (#81), with the network's training setup.

Same as the tuned network (train_nn.py, Kyle's settings): Adam, learning rate 0.001, batch size 64, up to 500 epochs,
early stopping with patience 30 on validation loss and the best epoch restored; loss = MSE on the log share +
years_weight x cross-entropy with inverse-frequency class weights; predictions capped at the largest training share;
seeds 0-4 with the mean of each metric reported. Reuses train_nn.class_weights, nn_model.combined_loss and
train_nn.evaluate. Validation only: the 2024-2025 test classes are never loaded.

Final mode (D-24, #107), once only: `--final` fits the chosen GRU (results/rnn_best_settings.json) on 2014-2023 for a
fixed number of epochs (FINAL_EPOCHS) with seeds 0-4, combines the seeds as the network does, predicts 2024-2025 and
writes results/test_predictions_rnn.csv. No scoring: src/final_test.py does that.

Usage: python src/train_rnn.py --group hitters [--seq-len 5] [--gru-hidden 32] [--dropout 0.3]
                                [--weight-decay 1e-4] [--years-weight 0.5] [--seeds 5]
       python src/train_rnn.py --final    (ONE-TIME test run, D-24)
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from nn_model import combined_loss
from rnn_data import FinalRNNData, RNNData, load_final, load_group
from rnn_model import ContractGRU
from salary_scale import from_share
from train_nn import FINAL_COLUMNS, class_weights, evaluate, set_determinism

ROOT = Path(__file__).parents[1]
FINAL_EPOCHS = {"hitters": 101, "pitchers": 134}  # rounded mean best validation epoch of the chosen GRU (D-24)
FINAL_SEEDS = range(5)


def _t(x, dtype=torch.float32):
    return torch.tensor(x, dtype=dtype)


def train(data: RNNData, seed: int = 0, epochs: int = 500, patience: int = 30, batch_size: int = 64,
          lr: float = 1e-3, weight_decay: float = 1e-4, gru_hidden: int = 32, dropout: float = 0.3,
          years_weight: float = 0.5, weighted: bool = True) -> tuple[ContractGRU, list[dict]]:
    """Fit on train, early-stop on validation loss, return the best model and per-epoch history."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    b = data.base
    st, xt, at, yt = _t(data.seq_train), _t(data.static_train), _t(b.y_log_share_train), _t(b.y_bucket_train, torch.long)
    sv, xv, av, yv = _t(data.seq_val), _t(data.static_val), _t(b.y_log_share_val), _t(b.y_bucket_val, torch.long)
    cw = class_weights(b.y_bucket_train) if weighted else None
    model = ContractGRU(st.shape[2], xt.shape[1], gru_hidden=gru_hidden, dropout=dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_loss, best_state, best_epoch, history = float("inf"), None, 0, []
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(st), generator=gen).split(batch_size):
            opt.zero_grad()
            loss, _, _ = combined_loss(*model(st[idx], xt[idx]), at[idx], yt[idx], years_weight, cw)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss, val_mse, val_ce = combined_loss(*model(sv, xv), av, yv, years_weight, cw)
        history.append({"epoch": epoch, "val_loss": val_loss.item(), "val_mse": val_mse.item(), "val_ce": val_ce.item()})
        if val_loss.item() < best_loss:
            best_loss, best_state, best_epoch = val_loss.item(), copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return model, history


def predict_val(model: ContractGRU, data: RNNData) -> tuple[np.ndarray, np.ndarray]:
    """Validation AAV in $M (share capped at the training maximum, D-19) and length class."""
    model.eval()
    with torch.no_grad():
        log_share, logits = model(_t(data.seq_val), _t(data.static_val))
    share = np.exp(np.minimum(log_share.numpy(), float(data.base.y_log_share_train.max())))
    return from_share(share, data.base.meta_val["offseason"]), logits.argmax(dim=1).numpy()


def run_seeds(data: RNNData, seeds, **train_kwargs) -> pd.DataFrame:
    """One metrics row per seed (train_nn.evaluate), with the best epoch."""
    rows = []
    for seed in seeds:
        model, history = train(data, seed=seed, **train_kwargs)
        rows.append({**evaluate(data.base, *predict_val(model, data)), "seed": seed,
                     "best_epoch": int(np.argmin([h["val_loss"] for h in history]))})
    return pd.DataFrame(rows)


def fit_fixed(data: FinalRNNData, seed: int, epochs: int, batch_size: int = 64, lr: float = 1e-3,
              weight_decay: float = 1e-4, gru_hidden: int = 32, dropout: float = 0.3, years_weight: float = 0.5,
              weighted: bool = True) -> ContractGRU:
    """Same optimisation as train(), for exactly `epochs` epochs and with no validation data."""
    set_determinism(seed)
    gen = torch.Generator().manual_seed(seed)
    s, x = _t(data.seq_fit), _t(data.static_fit)
    a, y = _t(data.y_log_share_fit), _t(data.y_bucket_fit, torch.long)
    cw = class_weights(data.y_bucket_fit) if weighted else None
    model = ContractGRU(s.shape[2], x.shape[1], gru_hidden=gru_hidden, dropout=dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(s), generator=gen).split(batch_size):
            opt.zero_grad()
            loss, _, _ = combined_loss(*model(s[idx], x[idx]), a[idx], y[idx], years_weight, cw)
            loss.backward()
            opt.step()
    return model.eval()


def ensemble_predictions(group: str, data: FinalRNNData, epochs: int, settings: dict, seeds=FINAL_SEEDS) -> pd.DataFrame:
    """As the network: average the seeds' log shares (then cap, then $M) and class probabilities (then argmax)."""
    kw = {k: v for k, v in settings.items() if k != "seq_len"}
    log_shares, probs = [], []
    for seed in seeds:
        model = fit_fixed(data, seed, epochs, **kw)
        with torch.no_grad():
            log_share, logits = model(_t(data.seq_pred), _t(data.static_pred))
        log_shares.append(log_share.numpy())
        probs.append(torch.softmax(logits, dim=1).numpy())
    capped = np.minimum(np.mean(log_shares, axis=0), data.y_log_share_fit.max())
    return pd.DataFrame({"model": "rnn", "group": group, "row_id": data.row_id,
                         "aav_pred_usd_m": from_share(np.exp(capped), data.offseason_pred),
                         "years_class_pred": np.mean(probs, axis=0).argmax(axis=1)}, columns=FINAL_COLUMNS)


def write_test_predictions(final: bool = False, out_dir: Path = ROOT / "results") -> pd.DataFrame:
    """Predict 2024-2025 for both groups with the chosen settings. Refuses unless final=True. Never scores."""
    if not final:
        raise RuntimeError("the 2024-2025 rows are only loaded with --final")
    path = out_dir / "test_predictions_rnn.csv"
    if path.exists():  # the test set is used once; checked before any row is loaded
        raise RuntimeError(f"{path} already exists; refusing to overwrite it")
    best = json.loads((ROOT / "results/rnn_best_settings.json").read_text())
    table = pd.concat([ensemble_predictions(g, load_final(g, best[g]["seq_len"], final=True), n, best[g])
                       for g, n in FINAL_EPOCHS.items()], ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print(f"torch {torch.__version__}: wrote {len(table)} predictions to {path}")
    return table


def main(argv=None) -> pd.DataFrame:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--group", choices=["hitters", "pitchers"])
    p.add_argument("--seq-len", type=int, default=5)
    p.add_argument("--gru-hidden", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--years-weight", type=float, default=0.5)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--final", action="store_true", help="once only: write 2024-2025 predictions, no scoring (D-24)")
    a = p.parse_args(argv)
    if a.final:
        return write_test_predictions(final=True)
    if a.group is None:
        p.error("--group is required unless --final")
    per_seed = run_seeds(load_group(a.group, a.seq_len), range(a.seeds), gru_hidden=a.gru_hidden,
                         dropout=a.dropout, weight_decay=a.weight_decay, years_weight=a.years_weight)
    print(per_seed.round(3).to_string(index=False))
    print("mean:", per_seed.drop(columns="seed").mean().round(3).to_dict())
    return per_seed


if __name__ == "__main__":
    main()
