"""Linear --final mode (#21, D-22). Train -> validation stands in for fit -> test; the 2024-2025 rows are never used."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np
import pandas as pd
import pytest
import linear_model as lm
from salary_scale import to_share


@pytest.fixture(scope="module")
def stand_in():
    """Real feature files with the test classes dropped right after reading; chosen alpha and C per group."""
    data = {g: df[df.offseason <= 2023] for g, df in lm.load_data().items()}
    chosen = pd.read_csv(lm.RESULTS_D19).set_index("group")
    out = {}
    for g in lm.GROUPS:
        train, val = lm.train_val_d19(data[g], g)
        alpha, C = float(chosen.loc[f"{g}s", "alpha_aav"]), float(chosen.loc[f"{g}s", "C_years"])
        out[g] = (train, val, lm.fit_predict_d19(train, val, g, alpha, C))
    return out


def test_format(stand_in):
    for g, (_, val, pred) in stand_in.items():
        assert list(pred.columns) == lm.PREDICTION_COLUMNS
        assert set(pred.model) == {"linear"} and set(pred.group) == {f"{g}s"}
        assert list(pred.row_id) == list(val.index)  # positions in contracts_features_<group>.csv
        assert pred.years_class_pred.between(0, 4).all() and (pred.aav_pred_usd_m > 0).all()


def test_same_model_as_validation(stand_in):
    """With the chosen alpha and C, the final-mode code reproduces the validation predictions exactly."""
    for g, (train, val, pred) in stand_in.items():
        fit = lm.fit_group_d19(train, val, g)
        assert np.allclose(pred.aav_pred_usd_m, lm.predict_aav_d19(fit["aav_model"], val, fit["cap"]))
        assert (pred.years_class_pred.to_numpy() == fit["years_model"].predict(val[lm.feature_columns_d19(g)])).all()


def test_cap_from_fit_rows(stand_in):
    for g, (train, val, pred) in stand_in.items():
        share = to_share(pred.aav_pred_usd_m, val.offseason)
        assert (np.log(share) <= lm.log_share(train).max() + 1e-9).all()


def test_final_split_on_made_up_rows():
    df = pd.DataFrame({"offseason": range(2014, 2026), "position": "SP", "prev_contract_aav": [np.nan, 4.0] * 6})
    fit, test = lm.final_split_d19(df, "pitcher")
    assert fit.offseason.tolist() == list(range(2014, 2024)) and test.offseason.tolist() == [2024, 2025]
    assert test.index.tolist() == [10, 11]  # row positions kept for row_id
    assert set(fit.position_bucket) == {"SP"} and fit.log1p_prev_contract_aav.tolist()[:2] == [0.0, np.log1p(4.0)]


def test_run_final_refuses_to_overwrite(tmp_path):
    out = tmp_path / "test_predictions_linear.csv"
    out.write_text("already run\n")
    with pytest.raises(FileExistsError):
        lm.run_final(out)
    assert out.read_text() == "already run\n"
