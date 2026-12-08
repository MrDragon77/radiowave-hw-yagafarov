"""Проверка расчёта по опубликованным значениям варианта 0."""
from pathlib import Path
from runpy import run_path
import pytest

MODULE = run_path(str(Path(__file__).resolve().parents[1] / "src" / "solution.py"))
REFERENCE = {
    "k": .2305, "alpha": .9176, "gammaR": 4.735,
    "Ls": 5.176, "Lg": 4.482, "r001": .7836, "zeta": 36.38,
    "Lr": 4.056, "nu001": 1.268, "Le": 5.143, "A001": 24.36,
    "A_0p001": 46.77, "A_0p003": 35.79, "A_0p03": 15.77,
    "A_0p1": 8.938, "A_0p3": 4.898, "A_1": 2.312, "A_3": 1.072, "A_5": .7298,
    "L5_0p01": 24.51, "L5_0p1": 8.538, "L5_1": 1.751,
    "mu_lnA": .1294, "sigma_lnA": 1.025, "Zfit_0p1": 9.251, "Zfit_0p01": 21.59,
    "gain_div": 22.04, "rho_r_500": .1803,
}


@pytest.fixture(scope="module")
def control_values():
    return MODULE["calculate"](MODULE["load_sites"]()["0"])


@pytest.mark.parametrize("key, expected", REFERENCE.items())
def test_control_variant(control_values, key, expected):
    assert control_values[key] == pytest.approx(expected, rel=.01)
