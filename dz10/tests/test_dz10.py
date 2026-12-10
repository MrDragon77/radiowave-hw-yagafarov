import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dz10.src.solution import main, calculate

EXPECTED = {
    "K": "3.981", "P_ray10": "0.09516", "P_rice10": "0.01646",
    "Z_ray99": "19.98", "Z_rice99": "11.55", "Z_ln99": "6.979",
    "vsat": "7.589", "mu": "964.6", "Tc_ms": "32.20", "df_T": "192.9",
    "ratio_T": "38.58", "f1000": "3.110", "sig_naive": "0.2484",
    "sig_kal": "0.1750", "sig_ridge": "0.1724", "gain_kal": "29.5",
    "gain_ridge": "30.6", "cos_ridge": "0.01475", "rms_raw": "0.3989",
    "rms_kf": "0.3929", "rms_ad": "0.3541", "gain_ad": "9.88",
}


def test_variant_zero_matches_printed_answers():
    result, _, _ = calculate(0)
    assert result.keys() == EXPECTED.keys()
    for key, printed in EXPECTED.items():
        precision = len(printed.partition(".")[2])
        assert result[key] == pytest.approx(float(printed), abs=0.5 * 10 ** -precision), key


def test_variant_ten_doppler_and_phase_comparison():
    result, (time, errors), motion = calculate(10)
    assert result["K"] == pytest.approx(10 ** 0.4)
    assert result["ratio_T"] == pytest.approx(result["df_T"] / 10)
    assert result["sig_kal"] < result["sig_ridge"] < result["sig_naive"]
    assert result["rms_raw"] < result["rms_ad"] < result["rms_kf"]
    assert len(time) == errors.shape[0] == 2397
    assert (1 <= motion[-1]).all() and (motion[-1] <= 400).all()


def test_submission_json(tmp_path, monkeypatch):
    output = tmp_path / "result_dz10.json"
    monkeypatch.setattr(sys, "argv", [
        "solution.py", "--dz", "dz10", "--variant", "10", "--json", str(output),
    ])
    main()
    document = json.loads(output.read_text(encoding="utf-8"))
    expected = calculate(10)[0]
    assert document["dz"] == "dz10"
    assert document["variant"] == 10
    assert document["values"] == pytest.approx(expected)
