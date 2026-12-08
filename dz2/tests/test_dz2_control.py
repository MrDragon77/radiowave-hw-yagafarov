"""Проверка всех ключей по опубликованным значениям варианта 0."""
from pathlib import Path
from runpy import run_path

import pytest

CALCULATE = run_path(str(Path(__file__).resolve().parents[1] / "src" / "solution.py"))["calculate"]

REFERENCE = {
    "eps1": 60.80,
    "eps2": 32.71,
    "ImK": 0.01957,
    "gamma_R_10": 0.03288,
    "gamma_R_100": 0.2263,
    "a": 0.004758,
    "b": 0.8391,
    "gamma_Rvar_num": 0.07097,
    "gamma_Rvar_an": 0.07100,
    "m_abs": 8.31,
    "D_valid_mm": 0.574,
    "Kl_10": 0.0534,
    "Kl_30": 0.470,
    "gamma_cloud": 0.235,
}


@pytest.fixture(scope="module")
def control_values():
    values, _, _ = CALCULATE(0)
    return values


@pytest.mark.parametrize("key, expected", REFERENCE.items())
def test_control_variant(control_values, key, expected):
    assert control_values[key] == pytest.approx(expected, rel=0.01)
