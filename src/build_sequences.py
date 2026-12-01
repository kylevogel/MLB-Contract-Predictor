"""Season-by-season sequences for the RNN experiment (#81).

For every contract in data/processed/contracts_features_<group>.csv (same rows, same order, so `row_id` lines up
with the feature files and the other models' predictions), the last SEQ_LEN completed seasons before signing,
oldest first: slot s1 = offseason-4 ... slot s5 = offseason (the last completed season, D-05), so no season after
signing is used. Hitters read the batting table, pitchers the pitching table (D-09: built separately).

Per season: hitters WAR, R, BA, OPS+, PA; pitchers WAR, ERA+, FIP, WHIP, IP; plus `s<k>_present` (1 if he played in
MLB that season, else 0 and the stats are blank). Unlike the 3-season averages (D-16), short seasons are kept and
playing time (PA / IP) is an input, so the model can weigh them itself. 2020 counting stats (WAR, R, PA, IP) are
scaled x 162/60 (D-15). Baseball-Reference IP like 6.1 means 6 1/3 innings and is converted to true innings.

Inputs : data/processed/contracts_features_{hitters,pitchers}.csv, data/raw/bref_{batting,pitching}.csv (2010-2025)
Outputs: data/processed/sequences_{hitters,pitchers}.csv
Usage  : python src/build_sequences.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
SEQ_LEN = 5
SCALE_2020 = 162 / 60
SEQ_STATS = {"hitter": ["war", "r", "ba", "ops_plus", "pa"], "pitcher": ["war", "era_plus", "fip", "whip", "ip"]}
COUNTING = ["war", "r", "pa", "ip"]


def true_innings(ip: pd.Series) -> pd.Series:
    """Baseball-Reference innings notation (6.1 = 6 1/3, 6.2 = 6 2/3) to innings as a number."""
    whole = np.floor(ip)
    return whole + np.round((ip - whole) * 10) / 3


def season_table(seasons: pd.DataFrame, group: str) -> pd.DataFrame:
    """One row per player-season with the group's sequence stats; 2020 counting stats scaled to 162 games."""
    t = seasons[["bbref_id", "season", *SEQ_STATS[group]]].copy()
    if "ip" in t:
        t["ip"] = true_innings(t["ip"].astype(float))
    cols = [c for c in COUNTING if c in t]
    t[cols] = t[cols].astype(float)
    t.loc[t.season == 2020, cols] *= SCALE_2020
    return t


def build_sequences(features: pd.DataFrame, seasons: pd.DataFrame, group: str) -> pd.DataFrame:
    """Wide table, one row per contract (same order as `features`): row_id, s1_* ... s5_*, s<k>_present."""
    c = features[["bbref_id", "offseason"]].reset_index(drop=True).rename_axis("row_id").reset_index()
    m = c.merge(season_table(seasons, group), on="bbref_id")
    m["slot"] = m.season - (m.offseason - SEQ_LEN)  # 1 = oldest ... SEQ_LEN = offseason
    m = m[m.slot.between(1, SEQ_LEN)]  # seasons after signing (slot > SEQ_LEN) are never used
    out = c[["row_id", "bbref_id", "offseason"]].copy()
    for k in range(1, SEQ_LEN + 1):
        s = m[m.slot == k].set_index("row_id")
        out[f"s{k}_present"] = out.row_id.isin(s.index).astype(int)
        for stat in SEQ_STATS[group]:
            out[f"s{k}_{stat}"] = out.row_id.map(s[stat])
    return out


def main() -> None:
    raw = {"hitter": pd.read_csv(ROOT / "data/raw/bref_batting.csv"),
           "pitcher": pd.read_csv(ROOT / "data/raw/bref_pitching.csv")}
    for group in ("hitter", "pitcher"):
        features = pd.read_csv(ROOT / f"data/processed/contracts_features_{group}s.csv")
        seq = build_sequences(features, raw[group], group)
        seq.to_csv(ROOT / f"data/processed/sequences_{group}s.csv", index=False)
        print(f"{group}s: {len(seq)} contracts, seasons present per contract: "
              f"{seq.filter(like='_present').sum(axis=1).value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main()
