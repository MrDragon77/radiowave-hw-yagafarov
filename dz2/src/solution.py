"""ДЗ-2: поглощение в дожде и облаке при 20 °C."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

C = 299_792_458
TEMPERATURE_K = 293.15
WATER_DENSITY = 1000
DB_KM = 4.343e3
RAIN_RATES = np.array([1, 2, 5, 10, 20, 50, 100])
DIAMETERS_MM = np.arange(1, 701) / 100
# ITU-R P.838-3, таблица 5: k_H, alpha_H, k_V, alpha_V.
RAIN_COEFFICIENTS = {
    4: (0.0001071, 1.6009, 0.0002461, 1.2476),
    5: (0.0002162, 1.6969, 0.0002428, 1.5317),
    6: (0.0007056, 1.5900, 0.0004878, 1.5728),
    7: (0.001915, 1.4810, 0.001425, 1.4745),
    8: (0.004115, 1.3905, 0.003450, 1.3797),
    9: (0.007535, 1.3155, 0.006691, 1.2895),
    10: (0.01217, 1.2571, 0.01129, 1.2156),
    11: (0.01772, 1.2140, 0.01731, 1.1617),
    12: (0.02386, 1.1825, 0.02455, 1.1216),
}


def variant_inputs(variant):
    if variant == 0:
        return 10, 25, 30, 0.5
    return 4 + variant % 9, 5 * (1 + variant % 8), 20 + 5 * (variant % 5), (1 + variant % 10) / 10


def water_permittivity(f_ghz):
    t = 300 / TEMPERATURE_K - 1
    eps_0 = 77.66 + 103.3 * t
    eps_1 = 0.0671 * eps_0
    eps_2 = 3.52
    f_p = 20.20 - 146 * t + 316 * t**2
    f_s = 39.8 * f_p
    return eps_2 + (eps_0 - eps_1) / (1 + 1j * f_ghz / f_p) + (eps_1 - eps_2) / (1 + 1j * f_ghz / f_s)


def wavelength_m(f_ghz):
    return C / (f_ghz * 1e9)


def clausius_mossotti(eps):
    return (eps - 1) / (eps + 2)


def rain_integrand(diameter_mm, rate, absorption_per_mm3):
    decay = 4.1 * rate**-0.21
    return absorption_per_mm3 * diameter_mm**3 * 8000 * np.exp(-decay * diameter_mm)


def cloud_coefficient(f_ghz):
    loss = -clausius_mossotti(water_permittivity(f_ghz)).imag
    return DB_KM * 6 * np.pi * loss * 1e-3 / (wavelength_m(f_ghz) * WATER_DENSITY)


def p840_coefficient(f_ghz):
    eps = water_permittivity(f_ghz)
    loss = -eps.imag
    eta = (2 + eps.real) / loss
    return 0.819 * f_ghz / (loss * (1 + eta**2))


def calculate(variant):
    f, rain_rate, f_cloud, water_content = variant_inputs(variant)
    eps = water_permittivity(f)
    k = clausius_mossotti(eps)
    wavelength = wavelength_m(f)
    # D задан в мм, поэтому D^3 в формуле сечения даёт множитель 10^-9.
    absorption_per_mm3 = np.pi**2 * (-k.imag) * 1e-9 / wavelength
    rates = np.union1d(RAIN_RATES, [rain_rate])
    integrands = rain_integrand(DIAMETERS_MM, rates[:, None], absorption_per_mm3)
    numerical = DB_KM * trapezoid(integrands, x=DIAMETERS_MM, axis=1)
    fit_points = np.isin(rates, RAIN_RATES)
    b, ln_a = np.polyfit(np.log(rates[fit_points]), np.log(numerical[fit_points]), 1)
    a = np.exp(ln_a)
    own_index = np.searchsorted(rates, rain_rate)
    gamma_own = numerical[own_index]
    decay = 4.1 * rain_rate**-0.21
    analytic = DB_KM * absorption_per_mm3 * 8000 * 6 / decay**4
    m_abs = abs(np.sqrt(eps))
    d_limit = 1e3 * 0.5 * wavelength / (np.pi * m_abs)
    large_diameters = np.r_[d_limit, DIAMETERS_MM[DIAMETERS_MM > d_limit]]
    large_fraction = DB_KM * trapezoid(
        rain_integrand(large_diameters, rain_rate, absorption_per_mm3),
        x=large_diameters,
    ) / gamma_own

    k_h, alpha_h, k_v, alpha_v = RAIN_COEFFICIENTS[f]
    horizontal = k_h * rates.astype(float)**alpha_h
    vertical = k_v * rates.astype(float)**alpha_v
    values = {
        "eps1": eps.real,
        "eps2": -eps.imag,
        "ImK": -k.imag,
        "gamma_R_10": numerical[np.searchsorted(rates, 10)],
        "gamma_R_100": numerical[np.searchsorted(rates, 100)],
        "a": a,
        "b": b,
        "gamma_Rvar_num": gamma_own,
        "gamma_Rvar_an": analytic,
        "m_abs": m_abs,
        "D_valid_mm": d_limit,
        "Kl_10": cloud_coefficient(10),
        "Kl_30": cloud_coefficient(30),
        "gamma_cloud": cloud_coefficient(f_cloud) * water_content,
    }
    details = {
        "ReK": k.real,
        "sigma_a_1_mm_m2": absorption_per_mm3,
        "P838_H": horizontal[own_index],
        "P838_V": vertical[own_index],
        "fraction_above_D_valid": large_fraction,
        "P840_Kl_10": p840_coefficient(10),
        "P840_Kl_30": p840_coefficient(30),
        "own_cloud_Kl": cloud_coefficient(f_cloud),
    }
    rows = np.column_stack((rates, numerical, a * rates.astype(float)**b, horizontal, vertical))
    return {key: float(value) for key, value in values.items()}, details, rows


def save_rain_outputs(directory, variant, values, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"rain_variant{variant}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["R_mm_h", "rayleigh_db_km", "fit_db_km", "p838_h_db_km", "p838_v_db_km"])
        writer.writerows(rows)

    f, own_rate, _, _ = variant_inputs(variant)
    rates, numerical, _, horizontal, vertical = rows.T
    fit_x = np.geomspace(rates.min(), rates.max(), 200)
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.loglog(fit_x, values["a"] * fit_x**values["b"], color="#1766a3", label="Степенная подгонка")
    fit_points = np.isin(rates, RAIN_RATES)
    ax.loglog(rates[fit_points], numerical[fit_points], "o", color="#1766a3", label="Интеграл Рэлея")
    ax.loglog(rates, horizontal, "^--", color="#a44514", label="P.838-3, горизонтальная")
    ax.loglog(rates, vertical, "s:", color="#327650", label="P.838-3, вертикальная")
    ax.loglog(own_rate, values["gamma_Rvar_num"], "D", color="#202326", label=f"Вариант {variant}: {own_rate} мм/ч")
    ax.set(title=f"Удельное затухание в дожде на {f} ГГц", xlabel="Интенсивность дождя, мм/ч", ylabel="Удельное затухание, дБ/км")
    ax.grid(which="major", alpha=0.3)
    ax.grid(which="minor", alpha=0.12)
    ax.legend()
    fig.savefig(directory / f"rain_variant{variant}.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dz", choices=["dz2"], default="dz2")
    parser.add_argument("--variant", type=int, default=0)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--save", action="store_true", help="сохранить таблицу и график в dz2/results")
    args = parser.parse_args()
    if args.variant < 0:
        parser.error("--variant должен быть неотрицательным")
    values, details, rows = calculate(args.variant)
    for key, value in (values | details).items():
        print(f"{key}: {value:.10g}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"dz": args.dz, "variant": args.variant, "values": values}
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.save:
        save_rain_outputs(Path(__file__).resolve().parents[1] / "results", args.variant, values, rows)


if __name__ == "__main__":
    main()
