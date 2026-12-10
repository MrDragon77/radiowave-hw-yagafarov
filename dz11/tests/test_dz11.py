import json
import sys
from pathlib import Path

import pytest
from scipy.stats import poisson

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dz11.src.solution import main, calculate

EXPECTED = {
    "Gt_dB": "106.15", "Gr_dB": "117.52", "theta_urad": "13.94",
    "Pthr_dBm": "-58.39", "m_air": "1.740", "tauR": "0.001492",
    "tauA": "0.02600", "Latm_dB": "0.2078", "gk_clear_1550": "0.1921",
    "gk_clear_850": "0.4195", "q_fog": "0", "gk_fog_1550": "56.63",
    "gk_fog_850": "56.63", "r0_zen": "0.1928", "sR2_zen": "0.06281",
    "sI2_zen": "0.06266", "sR2_eps": "0.1740", "sI2_eps": "0.1693",
    "sig_tilt": "3.186", "theta_up": "6.272", "Lnav_up": "-3.079",
    "Lsv": "-289.81", "Ppr": "-38.35", "Mzap": "20.05",
    "Z_p": "5.647", "Mreal": "17.55", "P_out": "0.001217",
    "N_ind": "6", "A3": "0.9089", "rho": "0.6703", "A2_corr": "0.6316",
    "ns": "2.462", "k_exact": "4", "Pd_exact": "0.2775",
    "k_gauss": "1.582", "Pd_gauss": "0.7459",
}


def test_variant_zero_matches_control():
    result, _, _ = calculate(0)
    assert result.keys() == EXPECTED.keys() | {"Eph", "r"}
    for key, printed in EXPECTED.items():
        precision = len(printed.partition(".")[2])
        assert result[key] == pytest.approx(float(printed), abs=0.5 * 10 ** -precision), key
    assert result["Eph"] == pytest.approx(1.2816e-19, abs=5e-24)
    assert result["r"] == pytest.approx(38179, abs=1)


def test_variant_ten_minimal_photon_threshold_and_station_count():
    result, height, profile = calculate(10)
    threshold = result["k_exact"]
    assert poisson.sf(threshold - 1, 0.2) <= 0.001 < poisson.sf(threshold - 2, 0.2)
    assert result["gk_fog_1550"] == result["gk_fog_850"] == pytest.approx(56.63272)
    assert result["Mzap"] - result["Mreal"] == pytest.approx(2.5)
    assert result["Z_p"] < result["Mreal"] - 12
    count = result["N_ind"]
    assert 1 - 0.45**(count - 1) < 0.99 <= 1 - 0.45**count
    assert len(height) == len(profile) == 30_001


def test_submission_json(tmp_path, monkeypatch):
    output = tmp_path / "result_dz11.json"
    monkeypatch.setattr(sys, "argv", [
        "solution.py", "--dz", "dz11", "--variant", "10", "--json", str(output),
    ])
    main()
    document = json.loads(output.read_text(encoding="utf-8"))
    expected = calculate(10)[0]
    assert document["dz"] == "dz11"
    assert document["variant"] == 10
    assert document["values"] == pytest.approx(expected)
