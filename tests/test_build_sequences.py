import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np
import pandas as pd
import pytest
import build_sequences as bs

ROOT = pathlib.Path(__file__).parents[1]

# Made-up players and numbers.
FEATURES = pd.DataFrame([{"bbref_id": "hitta01", "offseason": 2021}, {"bbref_id": "nobod01", "offseason": 2019}])
BATTING = pd.DataFrame([
    {"bbref_id": "hitta01", "season": s, "war": 1.0, "r": 30, "ba": .250, "ops_plus": 100, "pa": pa}
    for s, pa in [(2016, 600), (2017, 500), (2018, 400), (2020, 200), (2021, 6), (2022, 650)]
])  # 2016 is before the window, 2019 is missing, 2022 is after signing


@pytest.fixture
def seq():
    return bs.build_sequences(FEATURES, BATTING, "hitter")


def test_slots_oldest_first_and_nothing_after_signing(seq):
    r = seq.iloc[0]
    assert [r[f"s{k}_present"] for k in range(1, 6)] == [1, 1, 0, 1, 1]  # 2017, 2018, (2019 missing), 2020, 2021
    assert [r[f"s{k}_pa"] for k in (1, 2, 5)] == [500, 400, 6]          # short 2021 season kept, 2022 not used
    assert np.isnan(r["s3_war"])


def test_2020_counting_stats_scaled_rates_not(seq):
    r = seq.iloc[0]
    assert r["s4_pa"] == pytest.approx(200 * 162 / 60) and r["s4_war"] == pytest.approx(162 / 60)
    assert r["s4_ba"] == pytest.approx(.250) and r["s4_ops_plus"] == pytest.approx(100)


def test_rows_line_up_with_features_and_unknown_player_is_empty(seq):
    assert list(seq.row_id) == [0, 1] and list(seq.bbref_id) == ["hitta01", "nobod01"]
    assert seq.iloc[1].filter(like="_present").sum() == 0


def test_innings_notation():
    assert list(bs.true_innings(pd.Series([6.0, 6.1, 6.2]))) == pytest.approx([6.0, 6 + 1 / 3, 6 + 2 / 3])


@pytest.mark.parametrize("group", ["hitters", "pitchers"])
def test_committed_files_match_feature_rows(group):
    seq = pd.read_csv(ROOT / f"data/processed/sequences_{group}.csv")
    feats = pd.read_csv(ROOT / f"data/processed/contracts_features_{group}.csv")
    assert list(seq.row_id) == list(range(len(feats)))
    assert (seq.bbref_id == feats.bbref_id).all() and (seq.offseason == feats.offseason).all()
    assert (seq.s5_present == 1).any() and set(np.unique(seq.filter(like="_present"))) <= {0, 1}
