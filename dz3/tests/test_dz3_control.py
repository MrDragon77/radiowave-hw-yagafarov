"""Проверка всех ключей по опубликованным значениям варианта 0."""
from pathlib import Path
from runpy import run_path

import pytest

CALCULATE = run_path(str(Path(__file__).resolve().parents[1] / "src" / "solution.py"))["calculate"]

REFERENCE = {
    "K2_w": 0.9143, "K2_i": 0.1775, "ImK_w": 0.05737, "ImK_i": 2.78e-4,
    "abs_ratio": 0.00529, "Z_ratio": 0.231, "Dcrit_mm": 0.891, "x_hail": 6.29,
    "gR": 0.4314, "gs": 0.04314, "L_snow": 0.129, "L_rain_same": 1.29,
}


@pytest.fixture(scope="module")
def control_values():
    return CALCULATE(0)[0]


@pytest.mark.parametrize("key, expected", REFERENCE.items())
def test_control_variant(control_values, key, expected):
    assert control_values[key] == pytest.approx(expected, rel=0.01)
