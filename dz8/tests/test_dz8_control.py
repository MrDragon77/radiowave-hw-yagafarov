"""Проверка всех ключей по опубликованным результатам варианта 0."""
from pathlib import Path
from runpy import run_path
import pytest

CALCULATE = run_path(str(Path(__file__).resolve().parents[1] / "src" / "solution.py"))["calculate"]

REFERENCE = {
    "fc": 8.979, "dn_peak_L1": 16.3, "TEC_v": 31.0, "TEC_s": 53.8, "TEC_thin": 55.1,
    "TEC_ratio": 1.025, "dt_L1": 29.16, "dr_L1": 8.741, "dr_L2": 14.40, "dr_L5": 15.68,
    "kamp_L1L2": 2.978, "kamp_L1L5": 2.588, "om_L1": 14.66, "xpd_L1": 11.65,
    "Ldep_L1": .2873, "f_1deg": 6.031, "S4_f": .1903, "m_L1": 4.865,
    "Pfluc_L1": 11.48, "P_fade10": .02108, "mu_max": 551.9, "x_1dB": .5082, "T_1dB": 30.35,
    "hmin_500": 16.32, "d_trop": 781.5, "ZHD": 2.3040, "ZWD_mm": 215.96, "Tm": 286.31,
    "Pi": .16316, "IWV": 35.24, "IWV_book": 35.09, "dIWV_pct": .42,
}


@pytest.fixture(scope="module")
def control_values():
    return CALCULATE(0)


@pytest.mark.parametrize("key, expected", REFERENCE.items())
def test_control_variant(control_values, key, expected):
    assert control_values[key] == pytest.approx(expected, rel=.01)
