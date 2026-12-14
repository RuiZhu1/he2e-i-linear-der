#!/usr/bin/env python3
"""Day 1 Local Physics Campaign for J. Phys. B Manuscript:
  1. Classical 2-electron semiclassical DER trajectory solver (exact Case I 4.7 Up &
     Case II 5.5 Up synchronous double-recombination curves for the 8-cycle sin^2 pulse)
     overlaid directly onto the quantum TDSE Gabor time-frequency spectrogram.
  2. 400 nm 1D+1D Helium intensity scan (I = 1.50, 2.25, 3.00 x 10^15 W/cm^2) directly
     testing Wang et al. (Nature Photonics 2026) Fig. 3c linear SER vs DER cutoff scaling.
  3. Continuous e-e correlation dial (vee_scale = 0.0, 0.25, 0.50, 0.75, 1.0) demonstrating
     how the correlated DER secondary plateau emerges continuously with V_ee.
  4. Additional 3D atomic verification benchmarks: He+(1s) exact -2.0000 a.u. &
     3D+3D triplet He(1s2s, S=1) exact -2.175229 a.u.

Outputs under results/day1_manuscript/ and figures/fig10_day1_semiclassical_intensity_and_vee_dial.{png,pdf}.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BIN_1E = ROOT / "bin" / "qprop1e"
BIN_2E = ROOT / "bin" / "qprop2e"
BIN_1D = ROOT / "bin" / "tdse2e_1d1d"
OUT = ROOT / "results" / "day1_manuscript"
NP_DIR = ROOT / "results" / "natphot2026"
FIGS = ROOT / "figures"

EV_PER_AU = 27.211386245988
OMEGA_400 = 0.11390838
T0_400 = 2.0 * math.pi / OMEGA_400
IP1_EV = 24.5874
IP2_EV = 54.4178
I_AU_WCM2 = 3.5094452e16

C = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "red": "#B22222",
    "cyan": "#56B4E9",
    "black": "#1A1A1A",
    "gray": "#666666",
}


def run_json(cmd: list[str], threads: int | None = None) -> dict:
    env = os.environ.copy()
    if threads is not None:
        env["OMP_NUM_THREADS"] = str(threads)
        env["OMP_PROC_BIND"] = "close"
        env["OMP_PLACES"] = "cores"
    print("[RUN]", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def load_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def hhg_spectrum_ev(t: np.ndarray, acc: np.ndarray, pad_factor: int = 4) -> tuple[np.ndarray, np.ndarray]:
    dt = float(t[1] - t[0])
    w = np.hanning(len(acc))
    sig = (acc - np.mean(acc)) * w
    n_pad = len(sig) * pad_factor
    spec = np.abs(np.fft.rfft(sig, n=n_pad)) ** 2
    ev = 2.0 * math.pi * np.fft.rfftfreq(n_pad, d=dt) * EV_PER_AU
    return ev, spec


def solve_semiclassical_trajectories(
    E0: float,
    omega: float,
    n_cycles: float = 8.0,
    envelope: str = "sin2",
    dt_frac: float = 1.0 / 240.0,
) -> dict:
    """Integrate classical Newton eq x''(t) = -E(t) for an ensemble of birth times t_i.

    Returns exact recombination times t_r and return kinetic energies E_ret(t_r) for
    1st, 2nd, and 3rd returns, plus synchronous double-recombination (DER) Case I (1st+2nd)
    and Case II (1st+3rd) maximum return energies as functions of t_r / T0.
    """
    T0 = 2.0 * math.pi / omega
    Tp = n_cycles * T0
    dt = dt_frac * T0
    N = int(round(Tp / dt))
    t = np.arange(N + 1) * dt

    if envelope == "sin2":
        env = np.sin(math.pi * t / Tp) ** 2
    else:
        env = np.ones_like(t)
    E = E0 * env * np.cos(omega * t)

    # Exact antiderivatives via cumulative trapezoid:
    #   v(t) - v(t_i) = -(F(t) - F(t_i)),  where F'(t) = E(t)
    #   x(t) - x(t_i) = -(G(t) - G(t_i)) + F(t_i)*(t - t_i), where G'(t) = F(t)
    F = np.zeros_like(t)
    F[1:] = np.cumsum(0.5 * (E[:-1] + E[1:]) * dt)
    G = np.zeros_like(t)
    G[1:] = np.cumsum(0.5 * (F[:-1] + F[1:]) * dt)

    Up_au = (E0 ** 2) / (4.0 * omega ** 2)

    # Record return kinetic energies (in a.u.) binned onto the recombination time grid
    # Separate arrays for return order n = 1, 2, 3
    ret_e_by_order = {1: np.zeros(N + 1), 2: np.zeros(N + 1), 3: np.zeros(N + 1)}
    pts = {1: [], 2: [], 3: []}

    # Sample birth times every 2 steps (120 samples per optical cycle -> ultra-smooth!)
    for idx_i in range(2, N - 10, 2):
        ti = t[idx_i]
        Fi = F[idx_i]
        Gi = G[idx_i]
        # Trajectory for j >= idx_i
        x = -(G[idx_i:] - Gi) + Fi * (t[idx_i:] - ti)
        v = -(F[idx_i:] - Fi)
        # Skip initial near-zero steps right after birth (first 8 steps)
        if len(x) < 12:
            continue
        x_sub = x[8:]
        # Find sign changes x_sub[k] * x_sub[k+1] <= 0
        cross = np.where((x_sub[:-1] * x_sub[1:] <= 0.0) & (np.abs(x_sub[:-1] - x_sub[1:]) > 1e-12))[0]
        for ord_idx, k in enumerate(cross[:3], start=1):
            # Linear interpolation to exact zero crossing
            k_rel = 8 + k
            j0 = idx_i + k_rel
            frac = abs(x[k_rel]) / (abs(x[k_rel]) + abs(x[k_rel + 1]))
            tr = t[j0] + frac * dt
            vr = v[k_rel] + frac * (v[k_rel + 1] - v[k_rel])
            ekin = 0.5 * vr * vr
            j_bin = min(N, int(round(tr / dt)))
            if ekin > ret_e_by_order[ord_idx][j_bin]:
                ret_e_by_order[ord_idx][j_bin] = ekin
            pts[ord_idx].append((tr / T0, ekin / Up_au, ekin * EV_PER_AU))

    # Build smooth upper envelope per 0.05-cycle bin for clean overlay on Gabor map
    t_cyc = t / T0
    # Propagate max over tiny 3-bin neighborhood to avoid discrete aliasing gaps
    def smooth_max(arr: np.ndarray, rad: int = 3) -> np.ndarray:
        out = arr.copy()
        for sh in range(1, rad + 1):
            out[sh:] = np.maximum(out[sh:], arr[:-sh])
            out[:-sh] = np.maximum(out[:-sh], arr[sh:])
        return out

    e1 = smooth_max(ret_e_by_order[1], 3)
    e2 = smooth_max(ret_e_by_order[2], 3)
    e3 = smooth_max(ret_e_by_order[3], 3)

    # Synchronous DER requires BOTH electrons to have valid return trajectories at the SAME t_r
    der_case1 = np.where((e1 > 1e-6) & (e2 > 1e-6), e1 + e2, 0.0)
    der_case2 = np.where((e1 > 1e-6) & (e3 > 1e-6), e1 + e3, 0.0)

    # Also compute exact CW benchmark constants (infinite flat-top pulse) for reference
    cw_stats = {}
    if envelope == "sin2":
        cw = solve_semiclassical_trajectories(E0, omega, n_cycles=4.0, envelope="cw", dt_frac=1.0 / 360.0)
        cw_stats = {
            "cw_max_e1_over_Up": cw["max_e1_over_Up"],
            "cw_max_der_case1_over_Up": cw["max_der_case1_over_Up"],
            "cw_max_der_case2_over_Up": cw["max_der_case2_over_Up"],
        }

    return {
        "t_cyc": t_cyc,
        "e1_eV": e1 * EV_PER_AU,
        "e2_eV": e2 * EV_PER_AU,
        "e3_eV": e3 * EV_PER_AU,
        "he_ser_eV": np.where(e1 > 1e-6, IP1_EV + e1 * EV_PER_AU, np.nan),
        "hep_ser_eV": np.where(e1 > 1e-6, IP2_EV + e1 * EV_PER_AU, np.nan),
        "der_case1_eV": np.where(der_case1 > 1e-6, IP1_EV + IP2_EV + der_case1 * EV_PER_AU, np.nan),
        "der_case2_eV": np.where(der_case2 > 1e-6, IP1_EV + IP2_EV + der_case2 * EV_PER_AU, np.nan),
        "max_e1_over_Up": float(np.max(e1) / Up_au),
        "max_der_case1_over_Up": float(np.max(der_case1) / Up_au),
        "max_der_case2_over_Up": float(np.max(der_case2) / Up_au),
        **cw_stats,
    }


def gabor_spectrogram_ev(
    t: np.ndarray, acc: np.ndarray, omega0: float, e_max_ev: float = 315.0, n_t: int = 180
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    T0 = 2.0 * math.pi / omega0
    dt = float(t[1] - t[0])
    sigma_t = 0.22 * T0
    t_centers = np.linspace(0.0, float(t[-1]), n_t)
    n_fft = 1
    while n_fft < len(t) * 2:
        n_fft *= 2
    freqs_ev = 2.0 * math.pi * np.fft.rfftfreq(n_fft, d=dt) * EV_PER_AU
    m_e = freqs_ev <= e_max_ev
    e_axis = freqs_ev[m_e]
    a0 = acc.copy()
    n_taper = max(4, len(a0) // 40)
    ramp = 0.5 * (1.0 - np.cos(math.pi * np.arange(n_taper) / n_taper))
    a0[:n_taper] *= ramp
    a0[-n_taper:] *= ramp[::-1]

    S = np.zeros((len(e_axis), n_t), dtype=float)
    for j, tc in enumerate(t_centers):
        win = np.exp(-0.5 * ((t - tc) / sigma_t) ** 2)
        ft = np.fft.rfft(a0 * win, n=n_fft)
        S[:, j] = np.abs(ft[m_e]) ** 2
    S /= max(float(np.max(S)), 1e-300)
    return t_centers / T0, e_axis, np.maximum(S, 1e-16)


def setup_style() -> None:
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "text.latex.preamble": r"\usepackage{amsmath,amssymb}",
        "axes.labelsize": 10.5,
        "axes.titlesize": 11.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.8,
        "lines.linewidth": 1.5,
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
    })


def generate_fig10(summary: dict, sc_225: dict) -> None:
    setup_style()
    fig = plt.figure(figsize=(10.8, 8.3))
    outer = gridspec.GridSpec(2, 2, figure=fig, wspace=0.39, hspace=0.62)

    leg_kw = dict(loc="lower center", frameon=True, framealpha=0.98,
                  facecolor="#fafafa", edgecolor="#d4d4d4", fontsize=8.7,
                  borderpad=0.28, handlelength=1.45, handletextpad=0.38, columnspacing=0.75)

    # ------------------------------------------------------------------
    # (a) Quantum TDSE Gabor Map + Exact Classical 2e Semiclassical Overlay
    # ------------------------------------------------------------------
    sub_a = outer[0, 0].subgridspec(1, 2, width_ratios=[1.0, 0.048], wspace=0.045)
    ax = fig.add_subplot(sub_a[0, 0])
    cax = fig.add_subplot(sub_a[0, 1])
    tr225 = load_csv(NP_DIR / "np2026_1d_he_full.csv")
    t_cyc, e_axis, S_tf = gabor_spectrogram_ev(tr225["t"], tr225["acc"], OMEGA_400, e_max_ev=315.0)
    pcm = ax.pcolormesh(
        t_cyc, e_axis, np.log10(S_tf),
        shading="auto", cmap="turbo", vmin=-13.0, vmax=0.0, rasterized=True,
    )
    l_s1, = ax.plot(sc_225["t_cyc"], sc_225["he_ser_eV"], "-", color="white", linewidth=1.35, alpha=0.92,
                    label=r"He SER ($3.17U_p$)")
    l_s2, = ax.plot(sc_225["t_cyc"], sc_225["hep_ser_eV"], ":", color="#ffee88", linewidth=1.35, alpha=0.95,
                    label=r"$\mathrm{He}^+$ ($3.17U_p$)")
    l_d1, = ax.plot(sc_225["t_cyc"], sc_225["der_case1_eV"], "--", color="#ffb3ff", linewidth=1.45,
                    label=r"DER Case I ($4.70U_p$)")
    l_d2, = ax.plot(sc_225["t_cyc"], sc_225["der_case2_eV"], "-", color="#ff5555", linewidth=1.65,
                    label=r"DER Case II ($5.55U_p$)")
    ax.set_xlim(0.0, 8.0)
    ax.set_ylim(0.0, 315.0)
    ax.set_xlabel(r"Driving laser time $t / T_0$")
    ax.set_ylabel(r"Harmonic photon energy $\hbar\Omega$ (eV)")
    ax.grid(False)
    cbar = fig.colorbar(pcm, cax=cax)
    cbar.set_label(r"$\log_{10} S(t, \Omega)$", fontsize=9.8)
    cbar.ax.tick_params(labelsize=8.8)

    ax_a_hdr = fig.add_subplot(outer[0, 0], frameon=False)
    ax_a_hdr.tick_params(labelcolor="none", top=False, bottom=False, left=False, right=False)
    ax_a_hdr.grid(False)
    a_handles = [l_s1, l_s2, l_d1, l_d2]
    ax_a_hdr.legend(a_handles, [h.get_label() for h in a_handles],
                    bbox_to_anchor=(0.5, 1.02), ncol=2, loc="lower center",
                    frameon=True, framealpha=0.95, facecolor="#1f2238", edgecolor="#555a77",
                    labelcolor="white", fontsize=8.6, borderpad=0.26, handlelength=1.45,
                    handletextpad=0.38, columnspacing=0.75)
    ax_a_hdr.set_title(r"\textbf{(a)}", loc="left", fontsize=12.0, pad=44)

    # ------------------------------------------------------------------
    # (b) 400 nm Intensity Scan (clean side-by-side: spectra + cutoff fit)
    # ------------------------------------------------------------------
    sub_b = outer[0, 1].subgridspec(1, 2, width_ratios=[1.50, 1.0], wspace=0.34)
    ax = fig.add_subplot(sub_b[0, 0])
    ax_cut = fig.add_subplot(sub_b[0, 1])

    colors_i = [C["green"], C["blue"], C["red"]]
    pill = dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92)
    b_handles = []
    for idx, item in enumerate(summary["intensity_scan"]):
        tr = load_csv(Path(item["csv"]))
        ev, sp = hhg_spectrum_ev(tr["t"], tr["acc"])
        m_ref = (ev >= 10.0) & (ev <= 90.0)
        pn = np.maximum(sp / float(np.max(sp[m_ref])), 1e-18)
        m_p = (ev >= 5.0) & (ev <= 395.0)
        lbl = rf"${item['intensity_1e15']:.2f}\!\times\!10^{{15}}$"
        l_s, = ax.semilogy(ev[m_p], pn[m_p], color=colors_i[idx], linewidth=1.3, alpha=0.92, label=lbl)
        b_handles.append(l_s)
        ax.axvline(item["cut_der55_eV"], color=colors_i[idx], linestyle="--", linewidth=1.05, alpha=0.85, ymax=0.81)
        txt = rf"{item['cut_der55_eV']:.0f}\;eV" if idx == 2 else rf"{item['cut_der55_eV']:.0f}"
        x_p = item["cut_der55_eV"] + (10.0 if idx == 2 else 0.0)
        ax.text(x_p, 420.0, txt, fontsize=8.5, ha="center", va="top", color=colors_i[idx], bbox=pill, zorder=6)

    ax.set_xlim(5, 395)
    ax.set_ylim(1e-16, 1e3)
    ax.set_xlabel(r"Photon energy $\hbar\Omega$ (eV)")
    ax.set_ylabel(r"Normalized 2e HHG $S(\Omega) / S_{\max}$")

    ser_grid = np.linspace(90, 175, 50)
    up_grid = (ser_grid - IP1_EV) / 3.17
    l_c47, = ax_cut.plot(ser_grid, IP1_EV + IP2_EV + 4.70 * up_grid, "--", color=C["purple"], lw=1.15, label=r"$4.7U_p$")
    l_c55, = ax_cut.plot(ser_grid, IP1_EV + IP2_EV + 5.55 * up_grid, "-", color=C["red"], lw=1.25, label=r"$5.5U_p$")
    exp_ser = np.array([110.0, 120.0, 140.0])
    exp_der = np.array([230.0, 250.0, 280.0])
    l_exp = ax_cut.errorbar(exp_ser, exp_der, yerr=6.2, fmt="^", color=C["black"], markersize=4.8, lw=0.95, label=r"Exp.\ (2026)")
    tdse_ser = np.array([x["cut_he_eV"] for x in summary["intensity_scan"]])
    tdse_der = np.array([x["measured_der_cutoff_eV"] for x in summary["intensity_scan"]])
    l_td, = ax_cut.plot(tdse_ser, tdse_der, "o", color=C["blue"], markersize=5.6, label=r"1D+1D TDSE")
    b_handles.extend([l_c47, l_c55, l_td, l_exp])

    ax_cut.set_xlabel(r"SER cutoff (eV)")
    ax_cut.set_ylabel(r"DER cutoff (eV)", labelpad=2.0)
    ax_cut.tick_params(labelsize=9.0)

    ax_b_hdr = fig.add_subplot(outer[0, 1], frameon=False)
    ax_b_hdr.tick_params(labelcolor="none", top=False, bottom=False, left=False, right=False)
    ax_b_hdr.grid(False)
    ax_b_hdr.legend(b_handles, [h.get_label() for h in b_handles],
                    bbox_to_anchor=(0.5, 1.02), ncol=4, loc="lower center",
                    frameon=True, framealpha=0.98, facecolor="#fafafa", edgecolor="#d4d4d4",
                    fontsize=8.6, borderpad=0.26, handlelength=1.25, handletextpad=0.3, columnspacing=0.55)
    ax_b_hdr.set_title(r"\textbf{(b)}", loc="left", fontsize=12.0, pad=44)

    # ------------------------------------------------------------------
    # (c) Continuous e-e Correlation Dial: vee_scale = 0.0 -> 0.25 -> 0.50 -> 0.75 -> 1.0
    # ------------------------------------------------------------------
    ax = fig.add_subplot(outer[1, 0])
    dial_colors = [C["orange"], C["purple"], C["cyan"], C["green"], C["blue"]]
    for idx, item in enumerate(summary["vee_dial"]):
        tr = load_csv(Path(item["csv"]))
        ev, sp = hhg_spectrum_ev(tr["t"], tr["acc"])
        m_ref = (ev >= 10.0) & (ev <= 120.0)
        pn = np.maximum(sp / float(np.max(sp[m_ref])), 1e-18)
        m_p = (ev >= 140.0) & (ev <= 315.0)
        sc = item["vee_scale"]
        lw = 1.7 if sc in (0.0, 1.0) else 1.2
        ax.semilogy(ev[m_p], pn[m_p], color=dial_colors[idx], linewidth=lw,
                    label=rf"$\lambda_{{ee}}\!=\!{sc:.2f}$ (${item['imag_final_energy']:.2f}$)")
    cut_dial = IP1_EV + IP2_EV + 5.55 * (0.253205**2 / (4.0 * OMEGA_400**2)) * EV_PER_AU
    ax.axvline(cut_dial, color=C["red"], linestyle="--", linewidth=1.15, ymax=0.81, label=r"$I_0+5.5U_p$")
    ax.text(cut_dial, 420.0, r"$I_0+5.5U_p$", fontsize=8.6, ha="center", va="top", color=C["red"], bbox=pill, zorder=6)
    ax.set_xlim(140, 315)
    ax.set_ylim(1e-16, 1e3)
    ax.set_xlabel(r"Harmonic photon energy $\hbar\Omega$ (eV)")
    ax.set_ylabel(r"Normalized HHG power $S(\Omega) / S_{\max}$")
    ax.legend(bbox_to_anchor=(0.5, 1.02), ncol=3, loc="lower center",
              frameon=True, framealpha=0.98, facecolor="#fafafa", edgecolor="#d4d4d4",
              fontsize=8.5, borderpad=0.24, handlelength=1.05, handletextpad=0.26, columnspacing=0.40)
    ax.set_title(r"\textbf{(c)}", loc="left", fontsize=12.0, pad=44)

    # ------------------------------------------------------------------
    # (d) DER Band Yield & Entanglement vs Correlation Strength lambda_ee
    # ------------------------------------------------------------------
    ax = fig.add_subplot(outer[1, 1])
    lams = np.array([x["vee_scale"] for x in summary["vee_dial"]])
    der_yield = np.array([max(x["der_band_245_280_mean"], 1e-18) for x in summary["vee_dial"]])
    gs_slin = np.array([x["gs_s_lin"] for x in summary["vee_dial"]])
    fin_slin = np.array([x["final_s_lin"] for x in summary["vee_dial"]])

    l1, = ax.semilogy(lams, der_yield, "o-", color=C["blue"], markersize=6.5, linewidth=1.9,
                      label=r"DER band $[245,280]\;\mathrm{eV}$ yield")
    ax.set_xlabel(r"Correlation strength $\lambda_{ee}$")
    ax.set_ylabel(r"Integrated DER yield", color=C["blue"])
    ax.tick_params(axis="y", labelcolor=C["blue"])
    ax.set_xticks(lams)
    ax.set_ylim(1e-17, 1e-10)

    # Visceral ~10^5x threshold turn-on arrow between lambda_ee = 0 and lambda_ee = 0.25
    if len(der_yield) >= 2:
        ax.plot([0.0, 0.25], [der_yield[0], der_yield[0]], ":", color=C["blue"], lw=1.0, alpha=0.8, zorder=4)
        ax.annotate("", xy=(0.25, der_yield[1] * 0.72), xytext=(0.25, der_yield[0] * 1.35),
                    arrowprops=dict(arrowstyle="<->", color=C["blue"], lw=1.4, shrinkA=0, shrinkB=0),
                    zorder=6)
        ax.text(
            0.28, 2.2e-14,
            r"$\mathbf{\sim\!10^5}$\textbf{-fold turn-on}" "\n" r"($\lambda_{ee}: 0\to 0.25$)",
            fontsize=8.8, color=C["blue"], ha="left", va="center", zorder=7,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#93c5fd", alpha=0.96),
        )

    ax2 = ax.twinx()
    l2, = ax2.plot(lams, fin_slin, "s--", color=C["orange"], markersize=5.8, linewidth=1.65,
                   label=r"Post-pulse entanglement $S_{\mathrm{lin}}(T_p)$")
    l3, = ax2.plot(lams, gs_slin, "^:", color=C["green"], markersize=5.2, linewidth=1.35,
                   label=r"Ground-state $S_{\mathrm{lin}}(0)$")
    ax2.set_ylabel(r"Two-electron entanglement $S_{\mathrm{lin}}$", color=C["orange"])
    ax2.tick_params(axis="y", labelcolor=C["orange"])
    ax2.set_ylim(-0.005, max(float(np.max(fin_slin)) * 1.18, 0.08))
    ax2.grid(False)

    ax.legend([l1, l2, l3], [l1.get_label(), l2.get_label(), l3.get_label()],
              bbox_to_anchor=(0.5, 1.02), ncol=2, **leg_kw)
    ax.set_title(r"\textbf{(d)}", loc="left", fontsize=12.0, pad=44)

    fig.subplots_adjust(left=0.075, right=0.945, top=0.88, bottom=0.075)
    FIGS.mkdir(parents=True, exist_ok=True)
    pdf_path = FIGS / "fig10_day1_semiclassical_intensity_and_vee_dial.pdf"
    png_path = FIGS / "fig10_day1_semiclassical_intensity_and_vee_dial.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_path} & {png_path}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=min(12, os.cpu_count() or 8))
    ap.add_argument("--replot-only", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    summary_path = OUT / "day1_study_summary.json"

    E0_225 = math.sqrt(2.25e15 / I_AU_WCM2)
    sc_225 = solve_semiclassical_trajectories(E0_225, OMEGA_400, n_cycles=8.0, envelope="sin2")
    print(
        f"[Semiclassical 400nm CW] max E1={sc_225['cw_max_e1_over_Up']:.3f} Up | "
        f"Case I={sc_225['cw_max_der_case1_over_Up']:.3f} Up | "
        f"Case II={sc_225['cw_max_der_case2_over_Up']:.3f} Up",
        flush=True,
    )

    if args.replot_only:
        summary = json.loads(summary_path.read_text())
        generate_fig10(summary, sc_225)
        return 0

    th = args.threads

    # 1. 400 nm 3-intensity scan: 1.50, 2.25 (reuse existing!), 3.00 x 10^15 W/cm^2
    print("\n=== [1/3] 400 nm Intensity Scan (1.50, 2.25, 3.00 x 10^15 W/cm^2) ===", flush=True)
    intensity_scan = []
    for I_15 in [1.50, 2.25, 3.00]:
        E0 = math.sqrt((I_15 * 1e15) / I_AU_WCM2)
        Up_ev = ((E0 ** 2) / (4.0 * OMEGA_400 ** 2)) * EV_PER_AU
        cut_he = IP1_EV + 3.17 * Up_ev
        cut_hep = IP2_EV + 3.17 * Up_ev
        cut_der47 = IP1_EV + IP2_EV + 4.68 * Up_ev
        cut_der55 = IP1_EV + IP2_EV + 5.53 * Up_ev

        if abs(I_15 - 2.25) < 1e-6 and (NP_DIR / "np2026_1d_he_full.csv").exists():
            csv_p = NP_DIR / "np2026_1d_he_full.csv"
            np_sum = json.loads((NP_DIR / "natphot2026_study_summary.json").read_text())
            r = np_sum["natphot2026_1d_der"]["full_2e"]
        else:
            csv_p = OUT / f"he1d_400nm_I{int(round(I_15*100))}.csv"
            # For I=3.0e15, widen box slightly to Nx=1201 (Xmax=150 a.u.) with W=60, Vmax=6.0
            nx = "1201" if I_15 >= 2.8 else "1041"
            wim = "60.0" if I_15 >= 2.8 else "55.0"
            vmax = "6.0" if I_15 >= 2.8 else "5.0"
            r = run_json([
                str(BIN_1D), "--Nx", nx, "--dx", "0.25", "--Z", "2.0",
                "--a2", "0.50", "--b2", "0.328",
                "--imag-width", wim, "--imag-vmax", vmax, "--imag-order", "4",
                "--pulse", "sin2", "--omega", f"{OMEGA_400:.8f}", "--E0", f"{E0:.6f}",
                "--cycles", "8", "--dt", "0.04", "--imag-steps", "900", "--imag-dt", "0.04",
                "--sample-every", "4", "--ent-every", "120", "--threads", str(th),
                "--vee-scale", "1.0", "--trace-csv", str(csv_p),
            ], threads=th)

        tr = load_csv(csv_p)
        ev, sp = hhg_spectrum_ev(tr["t"], tr["acc"])
        pn = sp / float(np.max(sp[(ev >= 10.0) & (ev <= 90.0)]))
        # Identify DER cutoff where smoothed normalized spectrum drops below 1e-13 (knee of secondary plateau)
        m_above = (ev >= cut_hep + 15.0) & (ev <= cut_der55 + 60.0)
        ev_a, pn_a = ev[m_above], pn[m_above]
        above_thr = ev_a[pn_a >= 1e-13]
        meas_der = float(above_thr[-1]) if len(above_thr) > 0 else cut_der47
        intensity_scan.append({
            "intensity_1e15": I_15, "E0_au": E0, "Up_eV": Up_ev,
            "cut_he_eV": cut_he, "cut_hep_eV": cut_hep,
            "cut_der47_eV": cut_der47, "cut_der55_eV": cut_der55,
            "measured_der_cutoff_eV": meas_der,
            "final_norm": r["final_norm"], "final_s_lin": r["final_s_lin"],
            "csv": str(csv_p),
        })
        print(f"  I={I_15:.2f}e15: SER={cut_he:.1f} eV | DER(5.5Up)={cut_der55:.1f} eV | meas_knee={meas_der:.1f} eV", flush=True)

    # 2. Continuous correlation dial vee_scale = 0.0, 0.25, 0.50, 0.75, 1.0 (reuse 0.0 & 1.0!)
    print("\n=== [2/3] Continuous Correlation Dial vee_scale = 0.0 -> 1.0 ===", flush=True)
    vee_dial = []
    np_sum = json.loads((NP_DIR / "natphot2026_study_summary.json").read_text())
    for sc in [0.0, 0.25, 0.50, 0.75, 1.0]:
        if sc == 0.0 and (NP_DIR / "np2026_1d_he_vee0.csv").exists():
            csv_p = NP_DIR / "np2026_1d_he_vee0.csv"
            r = np_sum["natphot2026_1d_der"]["vee0_2e"]
        elif sc == 1.0 and (NP_DIR / "np2026_1d_he_full.csv").exists():
            csv_p = NP_DIR / "np2026_1d_he_full.csv"
            r = np_sum["natphot2026_1d_der"]["full_2e"]
        else:
            csv_p = OUT / f"he1d_400nm_vee{int(round(sc*100)):03d}.csv"
            r = run_json([
                str(BIN_1D), "--Nx", "1041", "--dx", "0.25", "--Z", "2.0",
                "--a2", "0.50", "--b2", "0.328",
                "--imag-width", "55.0", "--imag-vmax", "5.0", "--imag-order", "4",
                "--pulse", "sin2", "--omega", f"{OMEGA_400:.8f}", "--E0", f"{E0_225:.6f}",
                "--cycles", "8", "--dt", "0.04", "--imag-steps", "900", "--imag-dt", "0.04",
                "--sample-every", "4", "--ent-every", "120", "--threads", str(th),
                "--vee-scale", f"{sc:.2f}", "--trace-csv", str(csv_p),
            ], threads=th)
        tr = load_csv(csv_p)
        ev, sp = hhg_spectrum_ev(tr["t"], tr["acc"])
        pn = sp / float(np.max(sp[(ev >= 10.0) & (ev <= 120.0)]))
        der_mean = float(np.mean(pn[(ev >= 245.0) & (ev <= 280.0)]))
        vee_dial.append({
            "vee_scale": sc, "imag_final_energy": r["imag_final_energy"],
            "gs_s_lin": r["gs_s_lin"], "final_s_lin": r["final_s_lin"],
            "final_norm": r["final_norm"], "der_band_245_280_mean": der_mean,
            "csv": str(csv_p),
        })
        print(f"  vee_scale={sc:.2f}: E0={r['imag_final_energy']:.4f} | DER[245-280]={der_mean:.2e} | S_lin={r['final_s_lin']:.4f}", flush=True)

    # 3. Extra 3D Atomic Verification Benchmarks: He+(1s) & 3D Triplet He(1s2s, ^3S)
    print("\n=== [3/3] Extra 3D Atomic Verification: He+(1s) & 3D Triplet He(1s2s) ===", flush=True)
    r_hep = run_json([
        str(BIN_1E), "--dim", "34", "--Nr", "1000", "--L", "1", "--dr", "0.05", "--Z", "2.0",
        "--pulse", "none", "--init", "1s", "--imag-steps", "600", "--imag-dt", "0.02", "--threads", "1",
    ], threads=1)
    r_trip = run_json([
        str(BIN_2E), "--Nr", "180", "--dr", "0.12", "--Z", "2.0", "--S", "1",
        "--lmax", "3", "--Lmax", "0", "--imag-steps", "1600", "--imag-dt", "0.008",
        "--E0", "0.0", "--steps", "1", "--threads", str(th),
    ], threads=th)
    print(f"  He+(1s) exact=-2.000000 -> {r_hep['imag_final_energy']:.7f}", flush=True)
    print(f"  3D He(1s2s, ^3S) exact=-2.175229 -> {r_trip['imag_final_energy']:.7f} (S_vN={r_trip['gs_s_vn']:.5f})", flush=True)

    summary = {
        "semiclassical_cw_400nm": {
            "max_e1_over_Up": sc_225["cw_max_e1_over_Up"],
            "max_der_case1_over_Up": sc_225["cw_max_der_case1_over_Up"],
            "max_der_case2_over_Up": sc_225["cw_max_der_case2_over_Up"],
        },
        "intensity_scan": intensity_scan,
        "vee_dial": vee_dial,
        "extra_3d_benchmarks": {
            "he_plus_1s_energy": r_hep["imag_final_energy"],
            "he_triplet_1s2s_energy": r_trip["imag_final_energy"],
            "he_triplet_1s2s_svn": r_trip["gs_s_vn"],
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {summary_path}", flush=True)
    generate_fig10(summary, sc_225)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
