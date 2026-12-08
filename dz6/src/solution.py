"""ДЗ-6: дождевое затухание и доступность линии Земля–спутник."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtri

DIRECTORY = Path(__file__).resolve().parents[1]
PROBABILITIES = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 5)
FIT_PROBABILITIES = np.array([0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5, 10])
# Формулы (2)–(3), таблицы 1–4 P.838-3.
COEFFICIENTS = (
    ((-5.33980, -.10008, 1.13098), (-.35351, 1.26970, .45400), (-.23789, .86036, .15354), (-.94158, .64552, .16817)),
    ((-3.80595, .56934, .81061), (-3.44965, -.22911, .51059), (-.39902, .73042, .11899), (.50167, 1.07319, .27195)),
    ((-.14318, 1.82442, -.55187), (.29591, .77564, .19822), (.32177, .63773, .13164), (-5.37610, -.96230, 1.47828), (16.1721, -3.29980, 3.43990)),
    ((-.07771, 2.33840, -.76284), (.56727, .95545, .54039), (-.20238, 1.14520, .26809), (-48.2991, .791669, .116226), (48.5833, .791459, .116479)),
)
LINEAR = ((-.18961, .71147), (-.16398, .63297), (.67849, -1.95537), (-.053739, .83433))


def rain_coefficients(frequency, elevation, tilt):
    x = np.log10(frequency)
    fits = []
    for coefficients, (m, c) in zip(COEFFICIENTS, LINEAR, strict=True):
        a, b, w = np.asarray(coefficients).T
        fits.append(np.sum(a * np.exp(-((x - b) / w)**2)) + m * x + c)
    kh, kv = 10**fits[0], 10**fits[1]
    ah, av = fits[2:]
    weight_h = (1 + np.cos(np.deg2rad(elevation))**2 * np.cos(np.deg2rad(2 * tilt))) / 2
    k = kh * weight_h + kv * (1 - weight_h)
    alpha = (kh * ah * weight_h + kv * av * (1 - weight_h)) / k
    return k, alpha


def path_attenuation(f, elevation, latitude, rain_height, station_height, rain_rate, tilt):
    angle = np.deg2rad(elevation)
    sin_el, cos_el = np.sin(angle), np.cos(angle)
    dh = rain_height - station_height
    k, alpha = rain_coefficients(f, elevation, tilt)
    gamma = k * rain_rate**alpha
    ls = dh / sin_el if elevation >= 5 else 2 * dh / (np.sqrt(sin_el**2 + 2 * dh / 8500) + sin_el)
    lg = ls * cos_el
    r = 1 / (1 + .78 * np.sqrt(lg * gamma / f) - .38 * (-np.expm1(-2 * lg)))
    zeta = np.rad2deg(np.arctan2(dh, lg * r))
    lr = ls * r if zeta > elevation else dh / sin_el
    chi = max(36 - abs(latitude), 0)
    nu = 1 / (1 + np.sqrt(sin_el) * (31 * (-np.expm1(-elevation / (1 + chi))) * np.sqrt(lr * gamma) / f**2 - .45))
    le = lr * nu
    return {"k": k, "alpha": alpha, "gammaR": gamma, "Ls": ls, "Lg": lg, "Lr": lr,
            "Le": le, "r001": r, "zeta": zeta, "nu001": nu, "A001": gamma * le}


def attenuation_at(probability, a001, latitude, elevation):
    if np.any((np.asarray(probability) < .001) | (np.asarray(probability) > 5)):
        raise ValueError("Модель P.618 для A(p) ограничена диапазоном 0,001–5 %")
    sin_el = np.sin(np.deg2rad(elevation))
    c = 0.0
    if abs(latitude) < 36:
        c = .005 * (36 - abs(latitude))
        if elevation < 25:
            c += 1.8 - 4.25 * sin_el
    c = np.where(np.asarray(probability) < 1, c, 0)
    exponent = .655 + .033 * np.log(probability) - .045 * np.log(a001) - (1 - probability) * sin_el * c
    return a001 * (np.asarray(probability) / .01)**(-exponent)


def load_sites():
    return json.loads((DIRECTORY / "data/sites.json").read_text(encoding="utf-8"))


def calculate(site):
    f, elevation, tilt, hs = (site[key] for key in ("f", "elevation", "tilt", "hs"))
    latitude, p0 = site["lat"], site["P0"]
    values = path_attenuation(f, elevation, latitude, site["hR"], hs, site["R001"], tilt)
    a001 = values["A001"]

    def attenuation(p):
        return attenuation_at(p, a001, latitude, elevation)

    for p in PROBABILITIES:
        if p != .01:
            values[f"A_{p:g}".replace(".", "p")] = attenuation(p)
    for name in ("R001", "R01", "R1"):
        key = {"R001": "L5_0p01", "R01": "L5_0p1", "R1": "L5_1"}[name]
        values[key] = values["k"] * site[name]**values["alpha"] * values["Ls"]

    fit_p = FIT_PROBABILITIES[(FIT_PROBABILITIES < p0) & (FIT_PROBABILITIES <= 5)]
    sigma, mu = np.polyfit(-ndtri(fit_p / p0), np.log(attenuation(fit_p)), 1)
    values.update({
        "mu_lnA": mu, "sigma_lnA": sigma,
        "Zfit_0p1": np.exp(mu - sigma * ndtri(.1 / p0)),
        "Zfit_0p01": np.exp(mu - sigma * ndtri(.01 / p0)),
        "gain_div": a001 - attenuation(1),
        "rho_r_500": .7 * np.exp(-500 / 60) + .3 * np.exp(-(500 / 700)**2),
    })
    return {key: float(value) for key, value in values.items()}


def save_outputs(variant, site, values):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = DIRECTORY / "results"
    directory.mkdir(exist_ok=True)
    probability = np.array(PROBABILITIES)
    predicted = attenuation_at(probability, values["A001"], site["lat"], site["elevation"])
    chapter_points = {.01: values["L5_0p01"], .1: values["L5_0p1"], 1: values["L5_1"]}
    with (directory / f"attenuation_variant{variant}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["p_pct", "A_p618_dB", "L_chapter5_dB"])
        writer.writerows((p, a, chapter_points.get(p, "")) for p, a in zip(probability, predicted, strict=True))

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    dense_p = np.geomspace(.001, 5, 240)
    ax.loglog(dense_p, attenuation_at(dense_p, values["A001"], site["lat"], site["elevation"]),
              color="#1766a3", linewidth=2, label="ITU-R P.618-14")
    ax.scatter(probability, predicted, color="#1766a3", marker="o")
    ax.scatter(list(chapter_points), list(chapter_points.values()), facecolors="none",
               edgecolors="#a44514", linewidths=1.6, marker="D", s=70, label="Модель главы 5")
    ax.set(title=f"Дождевое затухание · {site['city']}, {site['f']} ГГц",
           xlabel="Доля времени превышения, %", ylabel="Затухание, дБ")
    ax.grid(which="major", alpha=.28)
    ax.grid(which="minor", alpha=.10)
    ax.legend()
    fig.savefig(directory / f"attenuation_variant{variant}.png", dpi=180)
    plt.close(fig)


def main():
    sites = load_sites()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dz", choices=["dz6"], default="dz6")
    parser.add_argument("--variant", choices=[int(key) for key in sites], type=int, default=0)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--save", action="store_true", help="сохранить таблицу и график в dz6/results")
    args = parser.parse_args()
    site = sites[str(args.variant)]
    values = calculate(site)
    for key, value in values.items():
        print(f"{key}: {value:.10g}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"dz": args.dz, "variant": args.variant, "values": values}, indent=2) + "\n", encoding="utf-8")
    if args.save:
        save_outputs(args.variant, site, values)


if __name__ == "__main__":
    main()
