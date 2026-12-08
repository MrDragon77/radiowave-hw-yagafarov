"""ДЗ-8: слой Чепмена, ионосферные эффекты и метеорология ГНСС."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import brentq
from scipy.special import fresnel, gammainc

DIRECTORY = Path(__file__).resolve().parents[1]
C = 299_792_458
R_EARTH = 6371
R_EFFECTIVE = 8500
B_TESLA = 50e-6
V_SAT = 7600
F_GHZ = np.array([1.57542, 1.22760, 1.17645])
TECU = 1e16
H_LIMIT = 2000


def variant_inputs(n):
    if n == 0:
        return (1e12, 300, 75, 30, .5, 3, 550, 20, 2.52, 1012, 300.15, 43.6, .03)
    return ((6 + n % 7) * 1e11, 280 + 10 * (n % 6), 60 + 5 * (n % 5),
            20 + 5 * (n % 11), (6 + n % 7) / 20, 1.5 + .5 * (n % 5),
            500 + 50 * (n % 5), 16 + n % 7, (120 + n % 11) / 50,
            1000 + 3 * (n % 7), 285 + 2 * (n % 11), 40 + 2 * (n % 9),
            (3 + 5 * (n % 6)) / 100)


def chapman(height, density, peak_height, scale):
    z = (np.asarray(height) - peak_height) / scale
    return density * np.exp(.5 * (1 - z - np.exp(-z)))


def electron_contents(density, peak_height, scale, elevation):
    height = np.arange(H_LIMIT + 1)
    vertical = trapezoid(chapman(height, density, peak_height, scale), x=height) * 1e3
    angle = np.deg2rad(elevation)
    radial = R_EARTH * np.sin(angle)
    s_end = np.sqrt(radial**2 + H_LIMIT * (2 * R_EARTH + H_LIMIT)) - radial
    path = np.r_[np.arange(0, s_end, 1), s_end]
    ray_heights = np.sqrt(R_EARTH**2 + path**2 + 2 * radial * path) - R_EARTH
    slant = trapezoid(chapman(ray_heights, density, peak_height, scale), x=path) * 1e3
    mapping = 1 / np.sqrt(1 - (R_EARTH * np.cos(angle) / (R_EARTH + peak_height))**2)
    return vertical, slant, vertical * mapping


def range_error(f_ghz, slant_electrons):
    return C * 1.345e-7 * slant_electrons / (np.asarray(f_ghz) * 1e9)**2


def noise_amplification(f1, f2):
    return np.sqrt(f1**4 + f2**4) / (f1**2 - f2**2)


def coherence_power(x):
    # Замена u = sqrt(2x)*s приводит интеграл к функциям Френеля.
    if x == 0:
        return 1.0
    sine, cosine = fresnel(np.sqrt(2 * x))
    return (sine**2 + cosine**2) / (2 * x)


def meteorology(ztd, pressure, surface_t, latitude, station_h):
    gravity_factor = 1 - .00266 * np.cos(np.deg2rad(2 * latitude)) - .00028 * station_h
    zhd = 1e-6 * 287.0 * 77.604 * pressure / (9.784 * gravity_factor)
    zwd_mm = 1e3 * (ztd - zhd)
    tm = 70.2 + .72 * surface_t
    k2_prime = (70.4 - .622 * 77.60) / 100
    k3 = 3.739e5 / 100
    pi = 1e6 / (1000 * 461.5 * (k3 / tm + k2_prime))
    iwv = pi * zwd_mm

    zhd_book = .0022768 * pressure / gravity_factor
    tm_book = 50.4 + .789 * surface_t
    pi_book = 1e6 / (1000 * 461.5 * (3776 / tm_book + .1652))
    iwv_book = pi_book * 1e3 * (ztd - zhd_book)
    return {"ZHD": zhd, "ZWD_mm": zwd_mm, "Tm": tm, "Pi": pi, "IWV": iwv,
            "IWV_book": iwv_book, "dIWV_pct": 100 * (iwv / iwv_book - 1)}


def calculate(variant):
    density, peak_h, scale, elevation, s4, fs, sat_h, platform_h, *station = variant_inputs(variant)
    fc = np.sqrt(80.616e-12 * density)
    delta_n_ppm = (1 - np.sqrt(1 - (fc / (F_GHZ[0] * 1000))**2)) * 1e6
    vtec, stec, tec_thin = electron_contents(density, peak_h, scale, elevation)
    ranges = range_error(F_GHZ, stec)
    faraday = 2.36e-14 * B_TESLA * stec / F_GHZ[0]**2
    faraday_deg = np.rad2deg(faraday)
    m = np.exp(5.69 * np.exp(-3.055 * s4) + .292 * np.exp(.344 * s4))
    mu = F_GHZ[0] * 1e9 * V_SAT**2 / (C * sat_h * 1e3)
    x_1db = brentq(lambda x: coherence_power(x) - 10**(-.1), 0, 1)
    orbit_radius = R_EFFECTIVE + platform_h
    hmin = orbit_radius * np.cos(500 / (2 * R_EFFECTIVE)) - R_EFFECTIVE
    d_trop = 2 * R_EFFECTIVE * np.arccos((R_EFFECTIVE + 11) / orbit_radius)

    values = {
        "fc": fc, "dn_peak_L1": delta_n_ppm,
        "TEC_v": vtec / TECU, "TEC_s": stec / TECU, "TEC_thin": tec_thin / TECU,
        "TEC_ratio": tec_thin / stec, "dt_L1": ranges[0] * 1e9 / C,
        "dr_L1": ranges[0], "dr_L2": ranges[1], "dr_L5": ranges[2],
        "kamp_L1L2": noise_amplification(F_GHZ[0], F_GHZ[1]),
        "kamp_L1L5": noise_amplification(F_GHZ[0], F_GHZ[2]),
        "om_L1": faraday_deg, "xpd_L1": -20 * np.log10(abs(np.tan(faraday))),
        "Ldep_L1": -10 * np.log10(np.cos(faraday)**2),
        "f_1deg": F_GHZ[0] * np.sqrt(abs(faraday_deg)),
        "S4_f": s4 * (F_GHZ[0] / fs)**1.5, "m_L1": m,
        "Pfluc_L1": 27.5 * s4**1.26,
        "P_fade10": 100 * gammainc(m, .1 * m),
        "mu_max": mu, "x_1dB": x_1db, "T_1dB": 1e3 * np.sqrt(x_1db / mu),
        "hmin_500": hmin, "d_trop": d_trop,
    }
    values.update(meteorology(*station))
    return {key: float(value) for key, value in values.items()}


def save_outputs(variant, values):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    density, peak_h, scale, *_ = variant_inputs(variant)
    directory = DIRECTORY / "results"
    directory.mkdir(exist_ok=True)
    heights = np.arange(H_LIMIT + 1)
    profile = chapman(heights, density, peak_h, scale)
    with (directory / f"profile_variant{variant}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["h_km", "electron_density_m-3"])
        writer.writerows(zip(heights, profile, strict=True))
    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    ax.plot(heights, profile / 1e11, color="#1766a3", linewidth=2)
    ax.axvline(peak_h, color="#555a60", linestyle=":", label=f"Высота максимума: {peak_h} км")
    ax.scatter(peak_h, density / 1e11, color="#a44514", zorder=5)
    ax.set(title="Профиль электронной концентрации в слое Чепмена",
           xlabel="Высота, км", ylabel="Концентрация, $10^{11}$ м$^{-3}$",
           xlim=(0, H_LIMIT), ylim=(0, None))
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig(directory / f"profile_variant{variant}.png", dpi=180)
    plt.close(fig)

    stec = values["TEC_s"] * TECU
    frequencies = np.unique(np.r_[np.geomspace(.1, 10, 250), F_GHZ])
    errors = range_error(frequencies, stec)
    with (directory / f"range_error_variant{variant}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["frequency_GHz", "range_error_m"])
        writer.writerows(zip(frequencies, errors, strict=True))
    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    ax.loglog(frequencies, errors, color="#1766a3", linewidth=2, label="Первый порядок")
    ax.scatter(F_GHZ, range_error(F_GHZ, stec), color="#a44514", zorder=5, label="L1, L2, L5")
    ax.set(title="Ионосферная ошибка дальности", xlabel="Частота, ГГц",
           ylabel="Ошибка дальности, м")
    ax.grid(which="major", alpha=.28)
    ax.grid(which="minor", alpha=.10)
    ax.legend()
    fig.savefig(directory / f"range_error_variant{variant}.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dz", choices=["dz8"], default="dz8")
    parser.add_argument("--variant", type=int, default=0)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--save", action="store_true", help="сохранить таблицы и рисунки в dz8/results")
    args = parser.parse_args()
    if args.variant < 0:
        parser.error("--variant должен быть неотрицательным")
    values = calculate(args.variant)
    for key, value in values.items():
        print(f"{key}: {value:.10g}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"dz": args.dz, "variant": args.variant, "values": values}, indent=2) + "\n", encoding="utf-8")
    if args.save:
        save_outputs(args.variant, values)


if __name__ == "__main__":
    main()
