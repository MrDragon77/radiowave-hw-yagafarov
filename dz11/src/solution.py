"""ДЗ-11. Оптическая линия связи ГСО — Земля."""

import argparse
import csv
import json
from math import ceil, cos, log, log10, pi, radians, sin, sqrt
from pathlib import Path

import numpy as np
from scipy.stats import norm, poisson

RESULTS = Path(__file__).resolve().parents[1] / "results"
LAMBDA = 1550e-9
DB_PER_NEPER_POWER = 4.343
PHOTON_ENERGY = 6.62607015e-34 * 299_792_458 / LAMBDA


def gain(diameter):
    return 0.55 * (pi * diameter / LAMBDA) ** 2


def kim_q(visibility):
    if visibility > 50:
        return 1.6
    if visibility > 6:
        return 1.3
    if visibility > 1:
        return 0.16 * visibility + 0.34
    return max(0.0, visibility - 0.5)


def kim(visibility, wavelength_nm):
    return DB_PER_NEPER_POWER * 3.912 / visibility * (wavelength_nm / 550) ** -kim_q(visibility)


def turbulence_profile(height, surface):
    return (0.00594 * (21 / 27) ** 2 * (1e-5 * height) ** 10 * np.exp(-height / 1000)
            + 2.7e-16 * np.exp(-height / 1500) + surface * np.exp(-height / 100))


def scintillation(rytov):
    strength = rytov ** (6 / 5)
    return float(np.expm1(0.49 * rytov / (1 + 1.11 * strength) ** (7 / 6)
                         + 0.51 * rytov / (1 + 0.69 * strength) ** (5 / 6)))


def calculate(variant):
    cycle = variant % 5
    aperture_cycle = variant % 4
    if variant == 0:
        dt, dr, elevation, clear, rate = 0.135, 0.5, 35, 23, 1
    else:
        dt, dr = 0.10 + 0.05 * aperture_cycle, 0.4 + 0.1 * cycle
        elevation, clear, rate = 30 + 5 * (variant % 6), 15 + 2 * cycle, 0.5 + 0.25 * cycle
    fog = 0.3 + 0.1 * cycle
    tau550 = 0.10 + 0.02 * cycle
    surface = 1.7e-14 * (1 + 0.2 * cycle)
    availability = 0.55 + 0.03 * cycle
    separation = 200 + 100 * aperture_cycle
    signal_dbm = -92 + cycle
    background = 0.20 + 0.05 * cycle

    gt, gr = gain(dt), gain(dr)
    theta = sqrt(8 / gt)
    threshold_dbm = 10 * log10(1000 * 11.3 * PHOTON_ENERGY * rate * 1e9)
    sin_el = sin(radians(elevation))
    air = 1 / (sin_el + 0.50572 * (elevation + 6.08) ** -1.6364)
    microns = LAMBDA * 1e6
    rayleigh = 0.008569 * microns ** -4 * (1 + 0.0113 * microns ** -2 + 0.00013 * microns ** -4)
    aerosol = tau550 * (1550 / 550) ** -1.3
    atmosphere = DB_PER_NEPER_POWER * air * (rayleigh + aerosol)

    height = np.arange(30_001, dtype=float)
    profile = turbulence_profile(height, surface)
    wave_number = 2 * pi / LAMBDA
    fried = float((0.423 * wave_number**2 * np.trapezoid(profile, height)) ** -0.6)
    rytov_zen = float(2.25 * wave_number ** (7 / 6) * np.trapezoid(profile * height ** (5 / 6), height))
    rytov_slant = rytov_zen / sin_el ** (11 / 6)
    index_zen, index_slant = scintillation(rytov_zen), scintillation(rytov_slant)
    uplink_diameter = 0.3
    tilt = sqrt(0.182 * (uplink_diameter / fried) ** (5 / 3) * (LAMBDA / uplink_diameter)**2)
    uplink_theta = sqrt(8 / gain(uplink_diameter))
    uplink_loss = -10 * log10(1 + 4 * (tilt / uplink_theta)**2)

    earth = 6371
    distance = sqrt((earth + 35786)**2 - (earth * cos(radians(elevation)))**2) - earth * sin_el
    spreading = 20 * log10(LAMBDA / (4 * pi * distance * 1000))
    received = 10 * log10(2000 * gt * gr) + spreading - atmosphere - 3 - 1.5 - 0.5
    margin = received - threshold_dbm
    log_variance = log(1 + index_slant)
    log_sigma = sqrt(log_variance)
    scint_margin = DB_PER_NEPER_POWER * (log_variance / 2 + norm.isf(0.001) * log_sigma)
    real_margin = margin - 1.5 - 1
    outage = norm.sf(((real_margin - 12) / DB_PER_NEPER_POWER - log_variance / 2) / log_sigma)

    count = ceil(log(0.01) / log(1 - availability))
    correlation = float(np.exp(-separation / 500))
    two_corr = 1 - (1 - availability)**2 - correlation * availability * (1 - availability)
    signal_photons = 0.5 * (10 ** (signal_dbm / 10) / 1000) * 1e-6 / PHOTON_ENERGY
    total_photons = signal_photons + background
    exact_threshold = int(poisson.isf(0.001, background)) + 1
    gaussian_threshold = background + norm.isf(0.001) * sqrt(background)

    result = dict(
        Gt_dB=10 * log10(gt), Gr_dB=10 * log10(gr), theta_urad=theta * 1e6,
        Eph=PHOTON_ENERGY, Pthr_dBm=threshold_dbm,
        m_air=air, tauR=rayleigh, tauA=aerosol, Latm_dB=atmosphere,
        gk_clear_1550=kim(clear, 1550), gk_clear_850=kim(clear, 850),
        q_fog=kim_q(fog), gk_fog_1550=kim(fog, 1550), gk_fog_850=kim(fog, 850),
        r0_zen=fried, sR2_zen=rytov_zen, sI2_zen=index_zen,
        sR2_eps=rytov_slant, sI2_eps=index_slant, sig_tilt=tilt * 1e6,
        theta_up=uplink_theta * 1e6, Lnav_up=uplink_loss,
        r=distance, Lsv=spreading, Ppr=received, Mzap=margin,
        Z_p=float(scint_margin), Mreal=real_margin, P_out=float(outage),
        N_ind=count, A3=1 - (1 - availability)**3, rho=correlation, A2_corr=two_corr,
        ns=signal_photons, k_exact=exact_threshold,
        Pd_exact=float(poisson.sf(exact_threshold - 1, total_photons)),
        k_gauss=float(gaussian_threshold),
        Pd_gauss=float(norm.sf((gaussian_threshold - total_photons) / sqrt(total_photons))),
    )
    return result, height, profile


def save_outputs(variant, result, height, profile):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / f"table_v{variant}.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("quantity", "value"))
        writer.writerows(result.items())

    fig, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    axis.semilogy(height / 1000, profile, color="#226e83", linewidth=2)
    axis.set(xlabel="Высота, км", ylabel=r"$C_n^2$, м$^{-2/3}$",
             title="Профиль турбулентности Хуфнагеля–Вэлли", xlim=(0, 30))
    axis.grid(which="major", alpha=0.25)
    fig.savefig(RESULTS / f"turbulence_v{variant}.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dz", choices=["dz11"], default="dz11")
    parser.add_argument("--variant", type=int, required=True)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if args.variant < 0:
        parser.error("номер варианта должен быть неотрицательным")
    result, height, profile = calculate(args.variant)
    target = args.json or RESULTS / "result_dz11.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    document = {"dz": args.dz, "variant": args.variant, "values": result}
    payload = json.dumps(document, indent=2, allow_nan=False)
    target.write_text(payload + "\n", encoding="utf-8")
    if args.save:
        save_outputs(args.variant, result, height, profile)
    print(payload)


if __name__ == "__main__":
    main()

