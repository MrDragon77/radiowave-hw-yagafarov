import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dz9.src.solution import main, calculate, detect, power

# Values and displayed precision from the assignment's variant-0 table.
CONTROL = {
    "r": "1213.2", "Lfs": "175.70", "Az": "0.0572", "Agas": "0.1353",
    "Tsky_clear": "11.05", "Tsky_rain": "142.7", "Trx": "75.09",
    "Tsys_clear": "145.7", "Tsys_rain": "277.3", "G": "35.33",
    "GT_clear": "13.70", "GT_rain": "10.90", "Lpol": "0.133",
    "CN0_clear": "76.33", "CN0_rain": "70.53", "dCN0": "5.80", "dT_dB": "2.80",
    "CN_clear": "16.33", "CN_rain": "10.53", "M_rain": "4.53",
    "Cf": "32.16", "CA": "9.79", "Ctau": "0.00", "Cth": "1.71", "Csig": "0.53",
    "XPD_rain": "24.61", "Cice": "1.23", "XPD_p": "23.38",
    "EN0": "13.01", "z": "40.0", "gam": "3.717",
    "Pd_nc": "0.9966", "Pd_known": "0.9994", "Pd_ray": "0.7197",
    "EN0_req_nc": "10.76", "EN0_req_known": "9.80", "EN0_req_ray": "18.10",
    "T_req_ms": "11.9", "Fam": "29.74", "Fag": "12.92", "Fa_tot": "29.83",
    "F_sys": "29.83", "D_ext": "28.33",
}


def test_variant_zero_matches_assignment():
    result = calculate(0)
    assert result.keys() == CONTROL.keys() | {"Ta_ext"}
    for key, printed in CONTROL.items():
        precision = len(printed.partition(".")[2])
        assert result[key] == pytest.approx(float(printed), abs=0.5 * 10 ** -precision), key
    assert result["Ta_ext"] == pytest.approx(278700, abs=50)


def test_variant_ten_boundary_and_detection_targets():
    from math import log10

    result = calculate(10)
    assert result["CA"] == pytest.approx(22.6 * log10(5))
    assert result["dCN0"] == pytest.approx(5 + result["dT_dB"])
    for index, key in enumerate(("EN0_req_nc", "EN0_req_known", "EN0_req_ray")):
        assert detect(power(result[key]))[index] == pytest.approx(0.9)


def test_submission_json(tmp_path, monkeypatch):
    output = tmp_path / "result_dz9.json"
    monkeypatch.setattr(sys, "argv", [
        "solution.py", "--dz", "dz9", "--variant", "10", "--json", str(output),
    ])
    main()
    document = json.loads(output.read_text(encoding="utf-8"))
    expected = calculate(10)
    assert document["dz"] == "dz9"
    assert document["variant"] == 10
    assert document["values"] == pytest.approx(expected)
