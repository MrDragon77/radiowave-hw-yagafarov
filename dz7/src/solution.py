"""ДЗ-7: построчные потери и дисперсия газов по ITU-R P.676-13."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

DIRECTORY = Path(__file__).resolve().parents[1]
P0 = 1013
F22 = 22.235
C = 299_792_458
HEIGHTS = np.arange(201) / 10
CHECK_FREQUENCIES = np.array([10, F22, 30, 60, 94, 118.75, 183.31])
OXYGEN = np.loadtxt(DIRECTORY / "src/p676_oxygen_lines.csv", delimiter=",", skiprows=1).T
WATER = np.loadtxt(DIRECTORY / "src/p676_water_lines.csv", delimiter=",", skiprows=1).T


def variant_inputs(n):
    if n == 0:
        return 15, .5, 30
    return 3 * (n % 8), (6 + n % 9) / 20, 15 + 5 * (n % 10)


def saturated_vapour(t_c):
    enhancement = 1 + 1e-4 * (7.2 + P0 * (.0320 + 5.9e-6 * t_c**2))
    exponent = (18.678 - t_c / 234.5) * t_c / (t_c + 257.14)
    return 6.1121 * enhancement * np.exp(exponent)


def atmosphere(heights, ground_c, ground_vapour):
    t0 = ground_c + 273.15
    lower = np.minimum(heights, 11)
    t = t0 - 6.5 * lower
    total = P0 * (t / t0)**(34.1632 / 6.5) * np.exp(-34.1632 * (heights - lower) / t)
    vapour = ground_vapour * np.exp(-heights / 2)
    return t, total - vapour, vapour


def line_parameters(temperature, dry, vapour):
    theta, p, e = (np.asarray(x)[..., None] for x in (300 / np.asarray(temperature), dry, vapour))
    f_o, a1, a2, a3, a4, a5, a6 = OXYGEN
    f_w, b1, b2, b3, b4, b5, b6 = WATER
    strength_o = a1 * 1e-7 * p * theta**3 * np.exp(a2 * (1 - theta))
    strength_w = b1 * 1e-1 * e * theta**3.5 * np.exp(b2 * (1 - theta))
    width_o = a3 * 1e-4 * (p * theta**(.8 - a4) + 1.1 * e * theta)
    width_o = np.sqrt(width_o**2 + 2.25e-6)
    width_w = b3 * 1e-4 * (p * theta**b4 + b5 * e * theta**b6)
    width_w = .535 * width_w + np.sqrt(.217 * width_w**2 + 2.1316e-12 * f_w**2 / theta)
    interference = (a5 + a6 * theta) * 1e-4 * (p + e) * theta**.8
    return (f_o, strength_o, width_o, interference), (f_w, strength_w, width_w, 0)


def line_sums(freq, parameters, real):
    f0, strength, width, interference = parameters
    f = np.asarray(freq)[..., None]
    minus, plus = f0 - f, f0 + f
    denominator_minus, denominator_plus = minus**2 + width**2, plus**2 + width**2
    if real:
        shape = (minus + interference * width) / denominator_minus \
            - (plus + interference * width) / denominator_plus
    else:
        shape = (width - interference * minus) / denominator_minus \
            + (width - interference * plus) / denominator_plus
    return np.sum(strength * (f / f0) * shape, axis=-1)


def refractivity(freq, temperature, dry, vapour, *, real=False):
    """Вернуть вклады сухого воздуха, пара и отдельно сухого континуума."""
    theta = 300 / np.asarray(temperature)
    f = np.asarray(freq)
    d = 5.6e-4 * (dry + vapour) * theta**.8
    if real:
        continuum = -6.14e-5 * dry * theta**2 * f**2 / (f**2 + d**2)
    else:
        continuum = f * dry * theta**2 * (
            6.14e-5 / (d * (1 + (f / d)**2))
            + 1.4e-12 * dry * theta**1.5 / (1 + 1.9e-5 * f**1.5)
        )
    oxygen, water = line_parameters(temperature, dry, vapour)
    return line_sums(f, oxygen, real) + continuum, line_sums(f, water, real), continuum


def attenuation(freq, temperature, dry, vapour):
    n_o, n_w, _ = refractivity(freq, temperature, dry, vapour)
    factor = .1820 * np.asarray(freq)
    return factor * n_o, factor * n_w


def zenith(freq, ground_c, ground_vapour):
    oxygen, water = attenuation(freq, *atmosphere(HEIGHTS, ground_c, ground_vapour))
    return trapezoid(oxygen + water, x=HEIGHTS)


def calculate(variant):
    t_c, humidity, fz = variant_inputs(variant)
    esat = saturated_vapour(t_c)
    e0 = humidity * esat
    t0, dry = t_c + 273.15, P0 - e0
    oxygen, water = attenuation(CHECK_FREQUENCIES, t0, dry, e0)
    values = {"esat": esat, "e0": e0, "rho": 216.7 * e0 / t0, "pdry": dry}
    names = ("g10", "g22", "g30", "g60", "g94", "g118", "g183")
    values.update(zip(names, oxygen + water, strict=True))
    values.update(w22=water[1], o60=oxygen[3])

    heights = np.array([0, 5, 10])
    state = atmosphere(heights, t_c, e0)
    _, water_lines = line_parameters(*state)
    width_22 = water_lines[2][:, 0]
    _, centers = attenuation(F22, *state)
    values.update({f"df_{h}": width for h, width in zip(heights, width_22, strict=True)})
    values.update({f"gc_{h}": center for h, center in zip(heights, centers, strict=True)})

    wet, dry_site = zenith(F22, 28, 20), zenith(F22, 10, 5)
    n_dry, _, continuum = refractivity(10, t0, P0, 0)
    phase_o, phase_w, _ = refractivity(np.array([50, 60, 70]), t0, dry, e0, real=True)
    ref = phase_o + phase_w
    values.update(
        Az=zenith(fz, t_c, e0), A22=zenith(F22, t_c, e0),
        Az22_wet=wet, Az22_dry=dry_site, Az22_ratio=wet / dry_site,
        alpha10=2 * np.pi * 10e9 / C * n_dry * 1e-6,
        gdry10=.1820 * 10 * n_dry, debye10=continuum / n_dry,
        Np_50=ref[0], Np_60=ref[1], Np_70=ref[2], phi_60=-1.2008 * 60 * ref[1],
    )
    return {key: float(value) for key, value in values.items()}


def save_outputs(variant, values):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_c, _, _ = variant_inputs(variant)
    t0, dry, e0 = t_c + 273.15, values["pdry"], values["e0"]
    directory = DIRECTORY / "results"
    directory.mkdir(exist_ok=True)
    f = np.unique(np.r_[np.arange(10, 3501) / 10, np.arange(5400, 6701) / 100,
                        np.arange(11700, 12001) / 100, CHECK_FREQUENCIES])
    oxygen, water = attenuation(f, t0, dry, e0)
    total = oxygen + water
    with (directory / f"spectrum_variant{variant}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["f_GHz", "dry_air_dB_km", "water_dB_km", "total_dB_km"])
        writer.writerows(zip(f, oxygen, water, total, strict=True))

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.loglog(f, total, color="#202326", linewidth=1.8, label="Сумма")
    ax.loglog(f, oxygen, color="#1766a3", label="O₂ и сухой континуум")
    ax.loglog(f, water, color="#a44514", label="Водяной пар")
    for low, high, nominal in [(26, 40, 30), (80, 110, 94)]:
        ax.axvspan(low, high, color="#327650", alpha=.13)
        ax.text(nominal, .52, f"Окно {nominal} ГГц", rotation=90, ha="center",
                va="center", transform=ax.get_xaxis_transform(), color="#245c41", fontsize=9)
    ax.set(title="Удельное газовое затухание у земли", xlabel="Частота, ГГц",
           ylabel="Удельное затухание, дБ/км", xlim=(1, 350))
    ax.grid(which="major", alpha=.25)
    ax.legend(loc="upper left")
    fig.savefig(directory / f"spectrum_variant{variant}.png", dpi=180)
    plt.close(fig)

    f = np.linspace(40, 80, 2001)
    n_o, n_w, _ = refractivity(f, t0, dry, e0, real=True)
    real = n_o + n_w
    with (directory / f"dispersion_variant{variant}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["f_GHz", "Np_dry_ppm", "Np_water_ppm", "Np_total_ppm", "phase_deg_km"])
        writer.writerows(zip(f, n_o, n_w, real, -1.2008 * f * real, strict=True))

    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    ax.plot(f, real, color="#1766a3", linewidth=2, label="Суммарная дисперсионная часть")
    ax.axhline(0, color="#555a60", linestyle=":", linewidth=1)
    ax.scatter([50, 60, 70], [values[f"Np_{x}"] for x in (50, 60, 70)], color="#a44514",
               zorder=5, label="50, 60 и 70 ГГц")
    ax.set(title="Действительная часть рефрактивности у земли", xlabel="Частота, ГГц",
           ylabel="N′, ppm", xlim=(40, 80))
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig(directory / f"dispersion_variant{variant}.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dz", choices=["dz7"], default="dz7")
    parser.add_argument("--variant", type=int, default=0)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--save", action="store_true", help="сохранить таблицы и рисунки в dz7/results")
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
