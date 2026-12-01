"""Inputs for the RNN experiment (#81): season sequences plus the network's non-stat inputs.

Two inputs per contract, hitters and pitchers prepared separately (D-09):
- the last `seq_len` (3, 4 or 5) completed seasons before signing, oldest first, from
  data/processed/sequences_<group>.csv (#82): the group's per-season stats plus a "present" flag. Stats are
  standardized with the mean and std of the training rows' present seasons; a missing season is all zeros with
  present = 0.
- the network's inputs from nn_data.prepare (same D-18 features, same train-only scaling), minus the 3-season
  averages and seasons_in_window, which the sequence replaces.
Targets and metadata come from nn_data.prepare unchanged. Only train (2014-2021) and validation (2022-2023) rows
are returned; the 2024-2025 test classes are never used.

prepare_final (D-24, #107) is the one-time final mode: fit on 2014-2023 and predict 2024-2025 only with final=True;
the default final=False is the stand-in (train -> validation) used by the tests.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import nn_data
from build_sequences import SEQ_STATS
from splits import split_by_group

ROOT = Path(__file__).parents[1]
MAX_LEN = 5


@dataclass
class RNNData:
    base: nn_data.GroupData  # targets, metadata (and the full static matrix) from the network's prep
    seq_train: np.ndarray    # (n_train, seq_len, n_stats + 1); last channel = present
    seq_val: np.ndarray
    static_train: np.ndarray
    static_val: np.ndarray
    static_names: list[str]
    seq_names: list[str]


def static_columns(feature_names: list[str], group: str) -> list[int]:
    """Indices of the network's inputs that stay: everything except the 3-season averages and seasons_in_window."""
    drop = set(nn_data.STATS[group]) | {"seasons_in_window"}
    return [i for i, n in enumerate(feature_names) if n not in drop]


def sequence_stats(group: str, playing_time: bool = True) -> list[str]:
    """Per-season stats fed to the GRU; playing_time=False drops PA / IP (the no-playing-time check, #81)."""
    return [s for s in SEQ_STATS[nn_data.GROUPS[group]] if playing_time or s not in ("pa", "ip")]


def sequence_array(seq: pd.DataFrame, group: str, seq_len: int,
                   playing_time: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Raw (n, seq_len, n_stats) stats and (n, seq_len) present flags for the last seq_len slots."""
    if not 1 <= seq_len <= MAX_LEN:
        raise ValueError(f"seq_len must be 1-{MAX_LEN}")
    stats, slots = sequence_stats(group, playing_time), range(MAX_LEN - seq_len + 1, MAX_LEN + 1)
    values = np.stack([seq[[f"s{k}_{s}" for s in stats]].to_numpy(float) for k in slots], axis=1)
    present = np.stack([seq[f"s{k}_present"].to_numpy(float) for k in slots], axis=1)
    return values, present


def prepare(features: pd.DataFrame, sequences: pd.DataFrame, group: str, seq_len: int,
            playing_time: bool = True) -> RNNData:
    """Split by offseason, then scale sequences and static inputs with training rows only."""
    base = nn_data.prepare(features, group)
    parts = split_by_group(features, nn_data.GROUPS[group])  # same rows and order as nn_data.prepare
    seq = sequences.set_index("row_id")
    raw = {k: sequence_array(seq.loc[parts[k].index], group, seq_len, playing_time) for k in ("train", "val")}
    v_tr, p_tr = raw["train"]
    present = p_tr.astype(bool)
    mean, std = np.nanmean(v_tr[present], axis=0), np.nanstd(v_tr[present], axis=0)
    std[std == 0] = 1.0

    def build(values: np.ndarray, pres: np.ndarray) -> np.ndarray:
        z = np.nan_to_num((values - mean) / std) * pres[..., None]  # missing seasons and blanks -> 0
        return np.concatenate([z, pres[..., None]], axis=2).astype(np.float32)

    keep = static_columns(base.feature_names, group)
    stats = sequence_stats(group, playing_time)
    return RNNData(base=base, seq_train=build(*raw["train"]), seq_val=build(*raw["val"]),
                   static_train=base.X_train[:, keep], static_val=base.X_val[:, keep],
                   static_names=[base.feature_names[i] for i in keep], seq_names=[*stats, "present"])


def load_group(group: str, seq_len: int, playing_time: bool = True) -> RNNData:
    """Read the feature and sequence files for 'hitters' or 'pitchers' and prepare train / validation arrays."""
    features = pd.read_csv(ROOT / f"data/processed/contracts_features_{group}.csv")
    sequences = pd.read_csv(ROOT / f"data/processed/sequences_{group}.csv")
    return prepare(features, sequences, group, seq_len, playing_time)


@dataclass
class FinalRNNData:
    seq_fit: np.ndarray
    static_fit: np.ndarray
    y_log_share_fit: np.ndarray
    y_bucket_fit: np.ndarray
    seq_pred: np.ndarray
    static_pred: np.ndarray
    offseason_pred: np.ndarray
    row_id: np.ndarray  # row position in contracts_features_<group>.csv


def prepare_final(features: pd.DataFrame, sequences: pd.DataFrame, group: str, seq_len: int,
                  final: bool = False) -> FinalRNNData:
    """Final mode: fit rows 2014-2023, predicted rows 2024-2025 (final=True); stand-in train -> validation otherwise.

    Static inputs come from nn_data.prepare_final (same rows, fill values and scaling from the fit rows); sequences are
    standardized with the fit rows' present seasons. No target of a predicted row is read.
    """
    static = nn_data.prepare_final(features, group, final)
    names = list(nn_data.build_frame(features.iloc[:0], group).columns)
    keep = static_columns(names, group)
    parts = split_by_group(features.reset_index(drop=True), nn_data.GROUPS[group])
    fit = pd.concat([parts["train"], parts["val"]]).sort_index() if final else parts["train"]  # as nn_data
    pred = parts["test"] if final else parts["val"]
    seq = sequences.set_index("row_id")
    v_fit, p_fit = sequence_array(seq.loc[fit.index], group, seq_len)
    v_pred, p_pred = sequence_array(seq.loc[pred.index], group, seq_len)
    present = p_fit.astype(bool)
    mean, std = np.nanmean(v_fit[present], axis=0), np.nanstd(v_fit[present], axis=0)
    std[std == 0] = 1.0

    def build(values: np.ndarray, pres: np.ndarray) -> np.ndarray:
        z = np.nan_to_num((values - mean) / std) * pres[..., None]
        return np.concatenate([z, pres[..., None]], axis=2).astype(np.float32)

    return FinalRNNData(seq_fit=build(v_fit, p_fit), static_fit=static.X_fit[:, keep],
                        y_log_share_fit=static.y_log_share_fit, y_bucket_fit=static.y_bucket_fit,
                        seq_pred=build(v_pred, p_pred), static_pred=static.X_pred[:, keep],
                        offseason_pred=static.offseason_pred, row_id=static.row_id)


def load_final(group: str, seq_len: int, final: bool = False) -> FinalRNNData:
    features = pd.read_csv(ROOT / f"data/processed/contracts_features_{group}.csv")
    sequences = pd.read_csv(ROOT / f"data/processed/sequences_{group}.csv")
    return prepare_final(features, sequences, group, seq_len, final)
