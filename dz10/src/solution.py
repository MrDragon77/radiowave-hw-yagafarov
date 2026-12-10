"""ДЗ - 10: замирания, доплеровский дрейф и слежение за фазой."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import ncx2, norm


def rms(error):
    return float(np.sqrt(np.mean(error**2)))


def update(x, p, y, r):
    nu = y - x[0]
    s = p[0, 0] + r
    g = p[:, 0] / s
    return x + g * nu, p - np.outer(g, p[0]), nu * nu / s


def predictors(rho, noise, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(6000) * 0.01
    d = np.zeros(6000)
    for k in range(1, len(t)):
        d[k] = rho * d[k - 1] + rng.normal(0, 0.05)
    phi = np.cumsum(d) + 0.1 * t * t
    y = np.unwrap((phi + rng.normal(0, noise, len(t)) + np.pi) % (2 * np.pi) - np.pi)
    dt = 0.01
    f = np.array([[1, dt], [0, 1]])
    q = 0.05**2 / dt**3 * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    x, p = np.array([y[0], 0]), np.eye(2)
    kal = np.empty(len(t) - 1)
    for k in range(len(kal)):
        x, p, _ = update(x, p, y[k], noise**2)
        x, p = f @ x, f @ p @ f.T + q
        kal[k] = x[0]
    features = np.lib.stride_tricks.sliding_window_view(np.diff(y), 8)[:-1]
    base = y[8:-1]
    target = phi[9:]
    cut = int(0.6 * len(target))
    train = features[:cut]
    # Use observed increments for fitting and true phase for held - out scoring.
    weights = np.linalg.solve(train.T @ train + 0.001 * np.eye(8), train.T @ np.diff(y)[8:8 + cut])
    err = np.column_stack((base - target, kal[8:] - target, base + features @ weights - target))[cut:]
    return t[9 + cut:], err


def maneuver(noise, seed):
    t = np.linspace(0, 10, 500)
    dt = t[1] - t[0]
    phi = 0.5 * t + 0.3 * np.sin(2 * t) + 1.5 * np.exp(-(t - 7)**2 / 0.15)
    y = phi + np.random.default_rng(seed).normal(0, noise, len(t))
    f = np.array([[1, dt], [0, 1]])
    q = 0.5 * np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]])
    outputs = []
    for adaptive in (False, True):
        x, p = np.array([y[0], 0]), np.diag([noise**2, 1])
        values = [y[0]]
        residuals = []
        scales = [1.]
        for sample in y[1:]:
            x, p = f @ x, f @ p @ f.T + scales[-1] * q
            x, p, normalized = update(x, p, sample, noise**2)
            residuals.append(normalized)
            scales.append(float(np.clip(np.mean(residuals[-8:]), 1, 400)) if adaptive else 1.)
            values.append(x[0])
        outputs.append(np.array(values))
    return t, phi, y, *outputs, np.array(scales)


def calculate(n):
    cycle = n % 5
    noise_cycle = n % 4
    if n == 0:
        kdb, sln, h, freq, duration = 6, 3, 550, 3, 200
        rho, noise, seed, sm = 0.95, 0.15, 7, 0.4
    else:
        kdb, sln, h = 4 + 2 * cycle, 2 + 0.5 * cycle, 500 + 50 * cycle
        freq, duration = 2 + n % 6, 100 + 50 * cycle
        rho, noise = 0.95 - 0.1 * noise_cycle, 0.15 + 0.05 * noise_cycle
        seed, sm = 100 + n, 0.3 + 0.05 * cycle
    k = 10**(kdb / 10)

    def ray(x):
        return -np.expm1(-x)

    def rice(x):
        return ncx2.cdf(2 * (k + 1) * x, 2, 2 * k)

    def margin(cdf):
        quantile = brentq(lambda x: cdf(x) - 0.01, 0, 1)
        return -10 * np.log10(quantile)

    v = np.sqrt(398600 / (6371 + h))
    drift = freq * 1e9 / 299792.458 * 6371 * v * v / ((6371 + h) * h)
    seconds = duration / 1000
    phase = predictors(rho, noise, seed)
    n0, nk, nr = (rms(e) for e in phase[1].T)
    motion = maneuver(sm, seed + 1000)
    _, truth, raw, fixed, adapt, _ = motion
    rr, rk, ra = map(rms, (raw - truth, fixed - truth, adapt - truth))
    result = dict(
        K=k, P_ray10=ray(0.1), P_rice10=rice(0.1),
        Z_ray99=margin(ray), Z_rice99=margin(rice), Z_ln99=sln * norm.isf(0.01),
        vsat=v, mu=drift, Tc_ms=1000 / np.sqrt(drift), df_T=drift * seconds,
        ratio_T=drift * seconds**2, f1000=freq * 1000 / drift,
        sig_naive=n0, sig_kal=nk, sig_ridge=nr,
        gain_kal=100 * (1 - nk / n0), gain_ridge=100 * (1 - nr / n0),
        cos_ridge=np.mean(1 - np.cos(phase[1][:, 2])),
        rms_raw=rr, rms_kf=rk, rms_ad=ra, gain_ad=100 * (1 - ra / rk),
    )
    return result, phase, motion


RESULTS = Path(__file__).resolve().parents[1] / "results"


def save_outputs(variant, result, phase, motion):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / f"table_v{variant}.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("quantity", "value"))
        writer.writerows(result.items())

    time, errors = phase
    fig, axes = plt.subplots(3, 1, figsize=(9, 6), sharex=True, sharey=True,
                             layout="constrained")
    names = ("Наивный", "Калман", "Ридж")
    keys = ("sig_naive", "sig_kal", "sig_ridge")
    for axis, error, name, key, color in zip(axes, errors.T, names, keys,
                                            ("#7b5543", "#236a92", "#23816a")):
        axis.plot(time, error, color=color, linewidth=.8,
                  label=f"{name} · СКО {result[key]:.4f} рад")
        axis.axhline(0, color="0.45", linewidth=.7)
        axis.grid(alpha=.22)
        axis.legend(loc="upper right")
    fig.suptitle("Ошибка прогноза на один шаг на отложенной выборке")
    fig.supylabel("Прогноз − истинная фаза, рад")
    axes[-1].set_xlabel("Время, с")
    fig.savefig(RESULTS / f"prediction_v{variant}.png", dpi=150)
    plt.close(fig)

    time, truth, measured, fixed, adaptive, scale = motion
    fig, (phase_axis, scale_axis) = plt.subplots(
        2, 1, figsize=(9, 6), sharex=True, height_ratios=(3, 1), layout="constrained"
    )
    phase_axis.scatter(time, measured, s=8, color="0.55", alpha=.44, label="Измерения")
    phase_axis.plot(time, truth, color="0.13", label="Истинная фаза")
    phase_axis.plot(time, fixed, "--", color="#a35429", label="Классический Калман")
    phase_axis.plot(time, adaptive, color="#1e7590", label="Адаптивный Калман")
    phase_axis.set(ylabel="Фаза, рад", title="Оценка фазы при манёвре")
    phase_axis.legend(loc="upper left")
    scale_axis.step(time, scale, where="post", color="#1e7590")
    scale_axis.set(xlabel="Время, с", ylabel="Масштаб s")
    for axis in (phase_axis, scale_axis):
        axis.axvline(7, color="0.5", linestyle=":", linewidth=1)
        axis.grid(alpha=.22)
    fig.savefig(RESULTS / f"maneuver_v{variant}.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dz", choices=["dz10"], default="dz10")
    parser.add_argument("--variant", type=int, required=True)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if args.variant < 0:
        parser.error("номер варианта должен быть неотрицательным")
    result, phase, motion = calculate(args.variant)
    target = args.json or RESULTS / "result_dz10.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    document = {"dz": args.dz, "variant": args.variant, "values": result}
    payload = json.dumps(document, indent=2, allow_nan=False)
    target.write_text(payload + "\n", encoding="utf-8")
    if args.save:
        save_outputs(args.variant, result, phase, motion)
    print(payload)


if __name__ == "__main__":
    main()

