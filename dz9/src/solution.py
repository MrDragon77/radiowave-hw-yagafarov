"""Расчёт бюджета, обнаружения и внешнего шума для ДЗ-9."""

import argparse
import csv
import json
from math import cos, log, log10, pi, radians, sin, sqrt
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.stats import ncx2, norm

FOLDER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOLDER.parent))
from dz7.src.solution import C, saturated_vapour, zenith

P_FA = 0.001
TARGET = 0.9
GAMMA = sqrt(-2 * log(P_FA))
NORMAL_THRESHOLD = norm.isf(P_FA)


def power(db):
    return 10 ** (db / 10)


def db(ratio):
    return 10 * log10(ratio)


def detect(energy):
    return (
        ncx2.sf(GAMMA ** 2, 2, 2 * energy),
        norm.sf(NORMAL_THRESHOLD - np.sqrt(2 * energy)),
        P_FA ** (1 / (1 + energy)),
    )


def calculate(variant):
    index = variant % 6
    cycle = variant % 5
    orbital = variant % 7
    polar = variant % 4
    freq = 12 + 2 * index
    theta = radians(25 + 5 * orbital)
    diameter = 0.6 + 0.1 * orbital
    altitude = 600 + 50 * cycle
    eirp = 10 + cycle
    bandwidth = (1 + 0.5 * cycle) * 1e6
    factor = power(1 + 0.1 * index)
    feeder = power(0.5 + 0.1 * cycle)
    rain = 3 + polar
    radius = 6371
    r = sqrt((radius + altitude) ** 2 - (radius * cos(theta)) ** 2) - radius * sin(theta)
    lfs = 20 * log10(r) + 20 * log10(freq * 1000) + 32.44
    az = float(zenith(freq, 15, 0.5 * saturated_vapour(15)))
    agas = az / sin(theta)
    tr = 290 * (factor - 1)
    gain = db(0.6 * (pi * diameter * freq * 1e9 / C) ** 2)
    lpol = -20 * log10(abs(cos(radians(10 + 5 * polar))))

    result = dict(r=r, Lfs=lfs, Az=az, Agas=agas, Trx=tr, G=gain, Lpol=lpol)
    for weather, extra in (("clear", 0), ("rain", rain)):
        transmission = power(-agas - extra)
        tsky = 275 * (1 - transmission) + 2.7 * transmission
        tsys = tsky + 15 + 290 * (feeder - 1) + feeder * tr
        gt = gain - db(tsys)
        cn0 = eirp + gt - lfs - agas - lpol - extra + 228.6
        for key, value in (("Tsky", tsky), ("Tsys", tsys), ("GT", gt),
                           ("CN0", cn0), ("CN", cn0 - db(bandwidth))):
            result[f"{key}_{weather}"] = value
    result.update(dCN0=result["CN0_clear"] - result["CN0_rain"],
                  dT_dB=db(result["Tsys_rain"] / result["Tsys_clear"]),
                  M_rain=result["CN_rain"] - 6)

    cf = 26 * log10(freq) + 4.1
    v = 12.8 * freq ** 0.19 if freq < 20 else 22.6
    ca = v * log10(rain)
    tau = radians(45 - 15 * polar)
    ctau = -db(1 - 0.484 * (1 + cos(4 * tau)))
    cth = -40 * log10(cos(theta))
    csig = 0.0053 * 10 ** 2
    xpd = cf - ca + ctau + cth + csig
    cice = xpd * (0.3 + 0.1 * log10(0.01)) / 2
    result.update(Cf=cf, CA=ca, Ctau=ctau, Cth=cth, Csig=csig,
                  XPD_rain=xpd, Cice=cice, XPD_p=xpd - cice)

    weak_cn0 = power(30 + index)
    energy = weak_cn0 * 0.02
    pd_nc, pd_known, pd_ray = map(float, detect(energy))
    req_nc = brentq(lambda en: detect(en)[0] - TARGET, 0, 100)
    req_known = (NORMAL_THRESHOLD - norm.isf(TARGET)) ** 2 / 2
    req_ray = log(P_FA) / log(TARGET) - 1
    result.update(EN0=db(energy), z=2 * energy, gam=GAMMA,
                  Pd_nc=pd_nc, Pd_known=pd_known, Pd_ray=pd_ray,
                  EN0_req_nc=db(req_nc), EN0_req_known=db(req_known),
                  EN0_req_ray=db(req_ray), T_req_ms=1000 * req_nc / weak_cn0)

    vhf = 50 + 10 * index
    environment = (76.8, 72.5, 67.2)[variant % 3]
    fam = environment - 27.7 * log10(vhf)
    fag = 52 - 23 * log10(vhf)
    fa = power(fam) + power(fag)
    system = fa - 1 + feeder * factor
    result.update(Fam=fam, Fag=fag, Fa_tot=db(fa), Ta_ext=290 * fa,
                  F_sys=db(system), D_ext=db(system / (feeder * factor)))
    return result


def save_outputs(variant, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = FOLDER / "results"
    folder.mkdir(exist_ok=True)
    with (folder / f"table_v{variant}.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("quantity", "value"))
        writer.writerows(result.items())

    energies = np.linspace(-5, 25, 400)
    fig, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
    names = ("Неизвестная фаза", "Известная фаза", "Релеевские замирания")
    req_keys = ("EN0_req_nc", "EN0_req_known", "EN0_req_ray")
    for probability, name, key in zip(detect(power(energies)), names, req_keys):
        line, = axis.plot(energies, probability, label=name)
        axis.scatter(result[key], TARGET, color=line.get_color(), zorder=3)
    axis.axhline(TARGET, color="0.35", linestyle="--", label="Цель 0,9")
    axis.set(xlabel="E/N₀, дБ", ylabel="Вероятность обнаружения", ylim=(0, 1.04),
             title="Обнаружение слабой несущей")
    axis.grid(alpha=0.25)
    axis.legend(loc="lower right")
    fig.savefig(folder / f"detection_v{variant}.png", dpi=150)
    plt.close(fig)

    initial = 10 + variant % 5 + 228.6
    increments = [result["GT_clear"], -result["Lfs"], -result["Agas"], -result["Lpol"]]
    levels = initial + np.r_[0, np.cumsum(increments)]
    fig, axis = plt.subplots(figsize=(10, 5), layout="constrained")
    width = 0.62
    for pos, (before, after) in enumerate(zip(levels[:-1], levels[1:]), 1):
        axis.bar(pos, abs(after - before), width, bottom=min(before, after),
                 color="#217a62" if after > before else "#b34c43")
        axis.annotate(f"{after - before:+.2f}", (pos, max(before, after)),
                      xytext=(0, 13 if pos == 3 else 5), textcoords="offset points", ha="center")
    for pos, level in enumerate(levels):
        axis.hlines(level, pos + width / 2, pos + 1 - width / 2, color="0.45")
    axis.bar([0, 5], [initial, levels[-1]], width, color="#264c78")
    for pos, level in ((0, initial), (5, levels[-1])):
        axis.annotate(f"{level:.2f}", (pos, level), xytext=(0, 5),
                      textcoords="offset points", ha="center")
    axis.set_xticks(range(6), ["ЭИИМ + 228,6", "G/T", "Свободное\nпространство",
                              "Газы", "Поляризация", "C/N₀"])
    axis.set(ylabel="Текущий уровень, дБ·Гц", ylim=(0, max(levels) + 22),
             title="Бюджет нисходящей линии в ясную погоду")
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.25)
    fig.savefig(folder / f"waterfall_v{variant}.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dz", choices=["dz9"], default="dz9")
    parser.add_argument("--variant", type=int, required=True)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--save", action="store_true", help="сохранить таблицу и графики")
    args = parser.parse_args()
    if args.variant < 0:
        parser.error("номер варианта должен быть неотрицательным")
    result = calculate(args.variant)
    target = args.json or FOLDER / "results" / "result_dz9.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    document = {"dz": args.dz, "variant": args.variant, "values": result}
    payload = json.dumps(document, indent=2, allow_nan=False)
    target.write_text(payload + "\n", encoding="utf-8")
    if args.save:
        save_outputs(args.variant, result)
    print(payload)


if __name__ == "__main__":
    main()

