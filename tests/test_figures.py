import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "figures"))
import pytest

pytest.importorskip("matplotlib")
import make_figures as mf


def test_all_figures_are_written(tmp_path):
    mf.main(tmp_path)
    names = ["data_split.png", "validation_aav.png", "validation_length.png"]
    assert sorted(p.name for p in tmp_path.iterdir()) == names
    assert all((tmp_path / n).stat().st_size > 10_000 for n in names)


def test_ranges_have_three_models_and_naive():
    table = mf.model_ranges("r2_log")
    assert len(table) == 8 and (table.low <= table.value).all() and (table.value <= table.high).all()
