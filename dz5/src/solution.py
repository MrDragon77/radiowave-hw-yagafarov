"""ДЗ-5: бюджет потерь в атмосфере для спутниковой линии."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

DIRECTORY = Path(__file__).resolve().parents[1]
FREQ_GHZ = 30
P0 = 1013
LAPSE_RATE = 6.5
HYDROSTATIC = 34.1632
GAMMA0 = 0.1
RAIN_K = 0.2291
RAIN_ALPHA = 0.9129
HEIGHT_KM = np.arange(201) / 10
ANGLES = np.arange(50, 901) / 10
# Запасы из variants_dz5.csv, по порядку вариантов 0–30.
MARGINS = (6, 5, 8, 10, 9, 12, 16, 19, 4, 7, 11, 15, 15, 19, 23, 27,
           5, 10, 14, 19, 20, 8, 11, 14, 3, 6, 9, 12, 11, 15, 18)


def variant_inputs(n):
    if n == 0:
        return 15, 0.7, 2, 11, 30, 10, 6
    return (5 + n % 21, (8 + n % 11) / 20, 1.5 + 0.25 * (n % 3),
            (9, 11, 16)[n % 3], 20 + 5 * (n % 11),
            5 * (1 + n % 8), MARGINS[n])


def saturated_vapour(t_c):
    enhancement = 1 + 1e-4 * (7.2 + P0 * (0.0320 + 5.9e-6 * t_c**2))
    exponent = (18.678 - t_c / 234.5) * t_c / (t_c + 257.14)
    return 6.1121 * enhancement * np.exp(exponent)


def profile(height, t0, e0, vapour_scale, tropopause):
    lower = np.minimum(height, tropopause)
    temperature = t0 - LAPSE_RATE * lower
    pressure = P0 * (temperature / t0)**(HYDROSTATIC / LAPSE_RATE)
    pressure *= np.exp(-HYDROSTATIC * (height - lower) / temperature)
    return temperature, pressure, e0 * np.exp(-height / vapour_scale)


def water_attenuation(t0, e0):
    """Величина в дБ/км по ITU-R P.676-13, только водяной пар."""
    f0, b1, b2, b3, b4, b5, b6 = np.loadtxt(
        DIRECTORY / "src/p676_water_lines.csv", delimiter=",", skiprows=1, unpack=True,
    )
    theta = 300 / t0
    dry_pressure = P0 - e0
    strength = b1 * 1e-1 * e0 * theta**3.5 * np.exp(b2 * (1 - theta))
    width = b3 * 1e-4 * (dry_pressure * theta**b4 + b5 * e0 * theta**b6)
    width = 0.535 * width + np.sqrt(0.217 * width**2 + 2.1316e-12 * f0**2 / theta)
    shape = FREQ_GHZ / f0 * (
        width / ((f0 - FREQ_GHZ)**2 + width**2)
        + width / ((f0 + FREQ_GHZ)**2 + width**2)
    )
    return 0.1820 * FREQ_GHZ * np.sum(strength * shape)


def calculate(variant):
    t0_c, humidity, scale, tropopause, angle, rain, margin = variant_inputs(variant)
    t0 = t0_c + 273.15
    esat = saturated_vapour(t0_c)
    e0 = humidity * esat
    t, p, e = profile(HEIGHT_KM, t0, e0, scale, tropopause)
    sine = np.sin(np.deg2rad(angle))
    h0 = t0_c / LAPSE_RATE
    h_rain = max(0, h0 + 0.36)
    gamma_rain = RAIN_K * rain**RAIN_ALPHA
    gas_zenith = GAMMA0 * scale * (-np.expm1(-20 / scale))
    rain_zenith = gamma_rain * h_rain
    zenith = gas_zenith + rain_zenith
    loss = zenith / np.sin(np.deg2rad(ANGLES))
    allowed = ANGLES[loss <= margin]
    if allowed.size == 0:
        raise ValueError("Запаса линии недостаточно даже при угле места 90°")
    gamma_w = water_attenuation(t0, e0)
    values = {
        "esat": esat, "e0": e0, "exp": HYDROSTATIC / LAPSE_RATE,
        "p_5": p[50], f"p_{tropopause}": p[10 * tropopause], "p_15": p[150],
        "T_15": t[150], "h0": h0, "hR": h_rain, "S": e0 * scale,
        "Lgas_an": gas_zenith / sine,
        "Lgas_left": GAMMA0 * np.exp(-np.arange(20) / scale).sum() / sine,
        "Lgas_mid": GAMMA0 * np.exp(-(np.arange(20) + 0.5) / scale).sum() / sine,
        "Lgas_trap01": trapezoid(GAMMA0 * np.exp(-HEIGHT_KM / scale), x=HEIGHT_KM) / sine,
        "gR": gamma_rain, "Lrain": rain_zenith / sine, "Ltot": zenith / sine,
        "beta_min": allowed[0], "gamma_w_30GHz": gamma_w,
    }
    details = {
        "S_to_20_km": e0 * scale * (-np.expm1(-20 / scale)),
        "beta_continuous_deg": np.rad2deg(np.arcsin(zenith / margin)),
        "remaining_margin_db": margin - values["Ltot"],
        "gamma_w_over_gamma0": gamma_w / GAMMA0,
    }
    return {key: float(value) for key, value in values.items()}, details, (t, p, e), loss


def save_outputs(variant, values, atmospheric_profile, loss):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, _, _, tropopause, angle, _, margin = variant_inputs(variant)
    directory = DIRECTORY / "results"
    directory.mkdir(exist_ok=True)
    with (directory / f"profile_variant{variant}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["h_km", "T_K", "P_hPa", "e_hPa"])
        writer.writerows(zip(HEIGHT_KM, *atmospheric_profile, strict=True))
    with (directory / f"budget_variant{variant}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["beta_deg", "extra_loss_db", "margin_db"])
        writer.writerows(zip(ANGLES, loss, np.full_like(ANGLES, margin), strict=True))

    fig, axes = plt.subplots(1, 3, figsize=(10, 4.5), sharey=True, layout="constrained")
    labels = ["Температура, К", "Полное давление, гПа", "Давление пара, гПа"]
    colors = ["#9c451f", "#1766a3", "#327650"]
    for ax, series, label, color in zip(axes, atmospheric_profile, labels, colors, strict=True):
        ax.plot(series, HEIGHT_KM, color=color, linewidth=2)
        ax.axhline(tropopause, color="#555a60", linestyle=":", label=f"Тропопауза, {tropopause} км")
        ax.set(xlabel=label, ylim=(0, 20))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Высота, км")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"Атмосферные профили · вариант {variant}")
    fig.savefig(directory / f"profile_variant{variant}.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.semilogy(ANGLES, loss, color="#1766a3", linewidth=2, label="Газовые и дождевые потери")
    ax.axhline(margin, color="#a44514", linestyle="--", label=f"Запас: {margin} дБ")
    limit = values["beta_min"]
    ax.axvline(limit, color="#4d5966", linestyle=":", label=f"Минимум по сетке: {limit:g}°")
    ax.scatter(angle, values["Ltot"], marker="D", color="#202326", zorder=5, label=f"Угол варианта: {angle}°")
    ax.set(title="Бюджет атмосферных потерь на 30 ГГц", xlabel="Угол места, градусы",
           ylabel="Дополнительные потери, дБ", xlim=(5, 90))
    ax.grid(which="major", alpha=0.25)
    ax.legend()
    fig.savefig(directory / f"budget_variant{variant}.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dz", choices=["dz5"], default="dz5")
    parser.add_argument("--variant", type=int, choices=range(len(MARGINS)), default=0, metavar="0–30")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--save", action="store_true", help="сохранить таблицы и рисунки в dz5/results")
    args = parser.parse_args()
    values, details, atmospheric_profile, loss = calculate(args.variant)
    for key, value in (values | details).items():
        print(f"{key}: {value:.10g}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"dz": args.dz, "variant": args.variant, "values": values}, indent=2) + "\n", encoding="utf-8")
    if args.save:
        save_outputs(args.variant, values, atmospheric_profile, loss)


if __name__ == "__main__":
    main()
