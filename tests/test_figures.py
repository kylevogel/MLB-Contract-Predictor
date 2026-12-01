import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "figures"))
import pandas as pd
import pytest

pytest.importorskip("matplotlib")
import make_figures as mf


def test_all_figures_are_written(tmp_path):
    mf.main(tmp_path, test_metrics=tmp_path / "absent.csv")
    names = ["data_split.png", "validation_aav.png", "validation_length.png"]
    assert sorted(p.name for p in tmp_path.iterdir()) == names
    assert all((tmp_path / n).stat().st_size > 10_000 for n in names)


def test_ranges_have_four_models_and_naive():
    table = mf.model_ranges("r2_log")
    assert list(table[table.group == "hitters"].model)[-2:] == ["RNN (GRU)", "Naive guess"]
    assert len(table) == 10 and (table.low <= table.value).all() and (table.value <= table.high).all()


def test_test_set_figures_from_made_up_metrics(tmp_path):
    rows = [{"model": key, "group": g, "metric": m, "value": 0.5, "ci_low": 0.4, "ci_high": 0.6,
             "naive": 0.2, "naive_ci_low": 0.1, "naive_ci_high": 0.3}
            for _, _, key in mf.MODELS for g in mf.GROUPS for m, _ in mf.AAV_PANELS + mf.LENGTH_PANELS]
    source = tmp_path / "made_up_metrics.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    mf.main(tmp_path, test_metrics=source)
    assert (tmp_path / "test_aav.png").exists() and (tmp_path / "test_length.png").exists()


@pytest.mark.parametrize("extra", [[], ["rnn"]])
def test_test_ranges_include_the_gru_only_when_scored(tmp_path, extra):
    keys = [key for _, _, key in mf.MODELS] + extra
    rows = [{"model": key, "group": g, "metric": "r2_log", "value": 0.5, "ci_low": 0.4, "ci_high": 0.6,
             "naive": 0.2, "naive_ci_low": 0.1, "naive_ci_high": 0.3} for key in keys for g in mf.GROUPS]
    source = tmp_path / "made_up_metrics.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    names = [name for name, _, _ in mf.MODELS] + (["RNN (GRU)"] if extra else []) + ["Naive guess"]
    table = mf.test_ranges("r2_log", source)
    for group in mf.GROUPS:
        assert list(table[table.group == group].model) == names
