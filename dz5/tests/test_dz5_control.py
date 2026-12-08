"""Проверка расчёта по результатам контрольного варианта 0."""
from pathlib import Path
from runpy import run_path
import pytest

CALCULATE = run_path(str(Path(__file__).resolve().parents[1] / "src" / "solution.py"))["calculate"]

REFERENCE = {
    "esat": 17.12, "e0": 11.99, "exp": 5.256, "p_5": 540.1, "p_11": 226.3,
    "p_15": 120.4, "T_15": 216.65, "h0": 2.308, "hR": 2.668, "S": 23.97,
    "Lgas_an": 0.4000, "Lgas_left": 0.5083, "Lgas_mid": 0.3958, "Lgas_trap01": 0.4001,
    "gR": 1.875, "Lrain": 10.00, "Ltot": 10.40, "gamma_w_30GHz": 0.0881,
}


@pytest.fixture(scope="module")
def control_values():
    return CALCULATE(0)[0]


@pytest.mark.parametrize("key, expected", REFERENCE.items())
def test_control_variant(control_values, key, expected):
    assert control_values[key] == pytest.approx(expected, rel=0.01)


def test_control_angle(control_values):
    assert control_values["beta_min"] == 60.1
