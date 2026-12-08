"""ДЗ-3: диэлектрические свойства льда, снег и град."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

C = 299_792_458
RHO_WATER = 1000
RHO_ICE = 917
T_ICE = 268.15
T_WATER = 293.15
B2 = 1.16e-11  # Лист справки ДЗ-3. Отличие от препринта описано в SOURCES.md.
K_VERTICAL_30 = 0.2291
ALPHA_VERTICAL_30 = 0.9129


def variant_inputs(n):
    if n == 0:
        return 30, 20, 2, 1.5, 30, 0.1
    return 10 * (1 + n % 4), 5 + 5 * (n % 8), 0.5 * (1 + n % 6), 1 + 0.25 * (n % 5), 15 + 5 * (n % 10), (1 + n % 4) / 20


def water_permittivity(f_ghz):
    # Двойная модель Дебая ITU-R P.840-9, как в ДЗ-2.
    t = 300 / T_WATER - 1
    eps_0 = 77.66 + 103.3 * t
    eps_1 = 0.0671 * eps_0
    eps_2 = 3.52
    f_p = 20.20 - 146 * t + 316 * t**2
    f_s = 39.8 * f_p
    return eps_2 + (eps_0 - eps_1) / (1 + 1j * f_ghz / f_p) + (eps_1 - eps_2) / (1 + 1j * f_ghz / f_s)


def ice_permittivity(f_ghz):
    theta = 300 / T_ICE - 1
    real = 3.1884 + 9.1e-4 * (T_ICE - 273)
    alpha = (0.00504 + 0.0062 * theta) * np.exp(-22.1 * theta)
    exp_b = np.exp(335 / T_ICE)
    delta_beta = np.exp(-9.963 + 0.0372 * (T_ICE - 273.16))
    beta = 0.0207 * exp_b / (T_ICE * (exp_b - 1)**2) + B2 * f_ghz**2 + delta_beta
    return complex(real, -(alpha / f_ghz + beta * f_ghz))


def cm_factor(eps):
    return (eps - 1) / (eps + 2)


def size_parameter(f_ghz, diameter_mm):
    return np.pi * diameter_mm * f_ghz * 1e6 / C


def calculate(variant):
    f, diameter, snow_rate, height, elevation, reduction = variant_inputs(variant)
    eps_water = water_permittivity(f)
    eps_ice = ice_permittivity(f)
    k_w, k_i = cm_factor(eps_water), cm_factor(eps_ice)
    k2_w, k2_i = abs(k_w)**2, abs(k_i)**2
    loss_w, loss_i = -k_w.imag, -k_i.imag
    density_ratio = RHO_WATER / RHO_ICE
    absorption_ratio = density_ratio * loss_i / loss_w
    reflectivity_ratio = density_ratio**2 * k2_i / k2_w
    m_abs = abs(np.sqrt(eps_ice))
    d_limit = (0.5 / m_abs) / size_parameter(f, 1)
    x_hail = size_parameter(f, diameter)
    rain_attenuation = K_VERTICAL_30 * snow_rate**ALPHA_VERTICAL_30
    snow_attenuation = reduction * rain_attenuation
    path = height / np.sin(np.deg2rad(elevation))
    values = {
        "K2_w": k2_w, "K2_i": k2_i, "ImK_w": loss_w, "ImK_i": loss_i,
        "abs_ratio": absorption_ratio, "Z_ratio": reflectivity_ratio,
        "Dcrit_mm": d_limit, "x_hail": x_hail, "gR": rain_attenuation,
        "gs": snow_attenuation, "L_snow": snow_attenuation * path,
        "L_rain_same": rain_attenuation * path,
    }
    details = {
        "eps_water": eps_water, "eps_ice": eps_ice, "K_water": k_w, "K_ice": k_i,
        "abs_reduction": 1 / absorption_ratio,
        "Z_db": 10 * np.log10(reflectivity_ratio), "m_abs": m_abs,
        "m_abs_x": m_abs * x_hail, "path_km": path,
    }
    return {key: float(value) for key, value in values.items()}, details


def save_hail_outputs(variant):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(__file__).resolve().parents[1] / "results"
    directory.mkdir(exist_ok=True)
    f, diameter, *_ = variant_inputs(variant)
    frequencies = [10, 20, 30, 40]
    diameters = np.arange(1, 51)
    curves = [size_parameter(frequency, diameters) for frequency in frequencies]
    limit = 0.5 / abs(np.sqrt(ice_permittivity(f)))
    with (directory / "hail_x.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["D_mm", *(f"x_{frequency}_GHz" for frequency in frequencies)])
        writer.writerows(zip(diameters, *curves, strict=True))

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for frequency, curve, color in zip(frequencies, curves, ["#2b73a6", "#368663", "#ae5228", "#7d4da3"], strict=True):
        ax.plot(diameters, curve, label=f"{frequency} ГГц", color=color, linewidth=2)
    ax.axhline(limit, color="#545861", linestyle="--", label=f"Граница Рэлея, x ≈ {limit:.3f}")
    ax.scatter(diameter, size_parameter(f, diameter), marker="D", color="#202326",
               zorder=5, label=f"Вариант {variant}: {diameter} мм, {f} ГГц")
    ax.set(title="Параметр размера градин", xlabel="Диаметр D, мм", ylabel="Параметр x",
           xlim=(1, 50), ylim=(0, None))
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    fig.savefig(directory / f"hail_variant{variant}.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dz", choices=["dz3"], default="dz3")
    parser.add_argument("--variant", type=int, default=0)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--save", action="store_true", help="сохранить таблицу и график в dz3/results")
    args = parser.parse_args()
    if args.variant < 0:
        parser.error("--variant должен быть неотрицательным")
    values, details = calculate(args.variant)
    for key, value in (values | details).items():
        print(f"{key}: {value:.10g}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"dz": args.dz, "variant": args.variant, "values": values}
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.save:
        save_hail_outputs(args.variant)


if __name__ == "__main__":
    main()
