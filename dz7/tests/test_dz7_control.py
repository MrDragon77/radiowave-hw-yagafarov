"""Проверка всех ключей по опубликованным результатам варианта 0."""
from pathlib import Path
from runpy import run_path
import pytest

CALCULATE = run_path(str(Path(__file__).resolve().parents[1] / "src" / "solution.py"))["calculate"]

REFERENCE = {
    "esat": 17.12, "e0": 8.561, "rho": 6.438, "pdry": 1004.4,
    "g10": .01306, "g22": .1682, "g30": .08178, "g60": 14.65,
    "g94": .3441, "g118": 1.847, "g183": 24.36, "w22": .1551, "o60": 14.52,
    "df_0": 2.854, "df_5": 1.619, "df_10": .8747,
    "gc_0": .1551, "gc_5": .02396, "gc_10": .003952,
    "Az": .2150, "A22": .4814, "Az22_wet": .9758, "Az22_dry": .3160, "Az22_ratio": 3.088,
    "alpha10": 9.374e-7, "gdry10": .00814, "debye10": .884,
    "Np_50": .2709, "Np_60": -.08207, "Np_70": -.4850, "phi_60": 5.913,
}


@pytest.fixture(scope="module")
def control_values():
    return CALCULATE(0)


@pytest.mark.parametrize("key, expected", REFERENCE.items())
def test_control_variant(control_values, key, expected):
    assert control_values[key] == pytest.approx(expected, rel=.01)
