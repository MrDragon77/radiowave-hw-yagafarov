"""ДЗ-4: геометрия трассы, профиль атмосферы и радиогоризонт."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

EARTH_KM = 6371
LAPSE_RATE = 6.5
HYDROSTATIC = 34.1632
TROPOPAUSE_KM = 11
VAPOUR_SCALE_KM = 2


def variant_inputs(n):
    if n == 0:
        return 35786, 2, 15, 1013, 0.7, 0.03
    return ((550, 20200, 35786)[n % 3], 1 + 0.5 * (n % 4), -10 + 2 * (n % 16),
            1000 + 5 * (n % 7), (10 + n % 9) / 20, (1 + n % 10) / 100)


def spherical_path(height_km, beta_deg):
    s = EARTH_KM * np.sin(np.deg2rad(beta_deg))
    q = height_km * (2 * EARTH_KM + height_km)
    # Рационализованная разность корней из формулы наклонной дальности.
    return q / (np.sqrt(s**2 + q) + s)


def flat_path(height_km, beta_deg):
    return height_km / np.sin(np.deg2rad(beta_deg))


def flat_error(height_km, beta_deg):
    spherical = spherical_path(height_km, beta_deg)
    return (flat_path(height_km, beta_deg) - spherical) / spherical


def saturated_vapour(t_c, p_hpa):
    enhancement = 1 + 1e-4 * (7.2 + p_hpa * (0.0320 + 5.9e-6 * t_c**2))
    exponent = (18.678 - t_c / 234.5) * t_c / (t_c + 257.14)
    return enhancement * 6.1121 * np.exp(exponent)


def atmosphere(height_km, t0_c, p0, humidity):
    """Профиль задания до верхней границы изотермического слоя (20 км)."""
    height = np.asarray(height_km)
    t0 = t0_c + 273.15
    lower_height = np.minimum(height, TROPOPAUSE_KM)
    temperature = t0 - LAPSE_RATE * lower_height
    pressure = p0 * (temperature / t0)**(HYDROSTATIC / LAPSE_RATE)
    pressure *= np.exp(-HYDROSTATIC * (height - lower_height) / temperature)
    vapour = humidity * saturated_vapour(t0_c, p0) * np.exp(-height / VAPOUR_SCALE_KM)
    return temperature, pressure, vapour


def refractivity(temperature, pressure, vapour):
    dry = 77.6 * (pressure - vapour) / temperature
    wet = 72 * vapour / temperature + 3.75e5 * vapour / temperature**2
    return dry, wet


def calculate(variant):
    satellite, layer, t0, p0, humidity, antenna = variant_inputs(variant)
    height = np.array([0, 1])
    profile = atmosphere(height, t0, p0, humidity)
    dry, wet = refractivity(*profile)
    n0, n1 = dry + wet
    gradient = n1 - n0  # Разность на интервале ровно 1 км.
    k = 1 / (1 + EARTH_KM * gradient * 1e-6)
    threshold = brentq(lambda beta: flat_error(layer, beta) - 0.1, 0.5, 90)
    values = {
        **{f"d_{angle}": spherical_path(satellite, angle) for angle in (5, 30, 90)},
        **{f"lsph_{angle}": spherical_path(layer, angle) for angle in (1, 5, 10)},
        **{f"lflat_{angle}": flat_path(layer, angle) for angle in (1, 5, 10)},
        "beta10": threshold,
        "N0": n0, "N1": n1, "dNdh": gradient, "k": k,
        "horizon_km": np.sqrt(2 * k * EARTH_KM * antenna),
        "horizon_geo_km": np.sqrt(2 * EARTH_KM * antenna),
    }
    details = {
        "saturation_at_ground_hPa": saturated_vapour(t0, p0),
        "N_dry_0": dry[0], "N_dry_1": dry[1],
        "N_wet_0": wet[0], "N_wet_1": wet[1],
    }
    return {key: float(value) for key, value in values.items()}, details


def save_outputs(variant, values):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, layer, t0, p0, humidity, _ = variant_inputs(variant)
    directory = Path(__file__).resolve().parents[1] / "results"
    directory.mkdir(exist_ok=True)
    beta = np.union1d(np.linspace(0.5, 90, 896), [1, 5, 10, values["beta10"]])
    spherical = spherical_path(layer, beta)
    flat = flat_path(layer, beta)
    with (directory / f"path_variant{variant}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["beta_deg", "spherical_km", "flat_km", "flat_error_pct"])
        writer.writerows(zip(beta, spherical, flat, 100 * (flat - spherical) / spherical, strict=True))
    heights = np.linspace(0, 20, 201)
    temperature, pressure, vapour = atmosphere(heights, t0, p0, humidity)
    dry, wet = refractivity(temperature, pressure, vapour)
    with (directory / f"profile_variant{variant}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["height_km", "T_K", "P_hPa", "e_hPa", "N_dry", "N_wet", "N"])
        writer.writerows(zip(heights, temperature, pressure, vapour, dry, wet, dry + wet, strict=True))

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.semilogy(beta, spherical, color="#1766a3", linewidth=2, label="Сферическая Земля")
    ax.semilogy(beta, flat, "--", color="#a44514", linewidth=2, label="Плоская Земля")
    threshold = values["beta10"]
    ax.axvline(threshold, color="#4d5966", linestyle=":", label=f"Ошибка 10% при {threshold:.2f}°")
    ax.set(title=f"Путь через слой толщиной {layer:g} км", xlabel="Угол места, градусы",
           ylabel="Длина пути, км", xlim=(0.5, 90))
    ax.grid(which="major", alpha=0.25)
    ax.legend()
    fig.savefig(directory / f"path_variant{variant}.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dz", choices=["dz4"], default="dz4")
    parser.add_argument("--variant", type=int, default=0)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--save", action="store_true", help="сохранить таблицы и график в dz4/results")
    args = parser.parse_args()
    if args.variant < 0:
        parser.error("--variant должен быть неотрицательным")
    values, details = calculate(args.variant)
    for key, value in (values | details).items():
        print(f"{key}: {value:.10g}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"dz": args.dz, "variant": args.variant, "values": values}, indent=2) + "\n", encoding="utf-8")
    if args.save:
        save_outputs(args.variant, values)


if __name__ == "__main__":
    main()
