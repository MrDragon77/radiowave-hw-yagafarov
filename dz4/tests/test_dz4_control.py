"""Проверка контрольного варианта по ответам курса."""
from pathlib import Path
from runpy import run_path

import pytest

CALCULATE = run_path(str(Path(__file__).resolve().parents[1] / "src" / "solution.py"))["calculate"]

REFERENCE = {
    "d_5": 41121, "d_30": 38609, "d_90": 35786,
    "lsph_1": 83.4, "lflat_1": 114.6,
    "lsph_5": 22.50, "lflat_5": 22.95,
    "beta10": 2.17, "N0": 326.7, "N1": 281.8, "dNdh": -44.9,
    "k": 1.401, "horizon_km": 23.1, "horizon_geo_km": 19.6,
}


@pytest.fixture(scope="module")
def control_values():
    return CALCULATE(0)[0]


@pytest.mark.parametrize("key, expected", REFERENCE.items())
def test_control_variant(control_values, key, expected):
    assert control_values[key] == pytest.approx(expected, rel=0.01)
