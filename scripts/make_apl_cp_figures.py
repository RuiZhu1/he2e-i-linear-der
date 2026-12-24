#!/usr/bin/env python3
"""
Unified publication figure generator for the revised APL Computational Physics manuscript:
  "Exact Full-Dimensional (3D+3D) Modeling of Correlated Two-Electron
   High-Harmonic Generation and Double-Electron Recombination in Helium"

Generates all 4 section-aligned, Global-Rule-compliant, zero-entanglement figures:
  - figures/fig1_methodology_benchmarks.{pdf,png}        (Sec. II: GS conv., dipole & MPI scaling)
  - figures/fig2_3d_der_dissection_convergence.{pdf,png} (Sec. III A: 3D dissection & convergence)
  - figures/fig3_cutoffs_and_gabor_3d.{pdf,png}          (Sec. III B: 3D scaling, unified cutoffs, Gabor)
  - figures/fig4_1d_dimensionality_and_dial.{pdf,png}    (Sec. III C: 3D vs 1D & continuous lambda_ee dial)
and exports all audited numbers to:
  - results/swarm_audit/apl_cp_unified_summary.json

Design standards:
  - Compact 10.0 x 8.40 in 2-column print canvases with large fonts (panels 15 pt, labels 13 pt,
    ticks 11.5 pt, legends 9.5-10.0 pt).
  - Zero subplot titles, zero interior text boxes/callouts, zero trailing 'x' suffixes.
  - One standardized light external legend box style across all 16 panels, with EVERY plotted
    curve/line represented in the legend and 0.00 pt horizontal & vertical alignment.
  - Unified two-segment piecewise-linear log10-envelope cutoff extraction applied identically
    to both 3D+3D and 1D+1D spectra with explicit uncertainty bars.
  - High-resolution Gabor spectrograms with sigma_t = 1/(3*omega) = 2.93 a.u. (0.053 T_0)
    and exact -dA/dt 8-cycle classical return overlays (SER 3.17, 1+2 4.70, 1+3 5.55, 1+1 6.35 Up).
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = Path(__file__).resolve().parent.parent
REAL_DIR = ROOT / "results" / "lineshine_real"
CLEAN_DIR = REAL_DIR / "step3_3dhe_clean"
HIGHI_DIR = REAL_DIR / "step3_3dhe_highI"
I200_DIR = REAL_DIR / "step3_3dhe_I200"
CONV_DIR = REAL_DIR / "step3_3dhe_conv"
DAY1_DIR = ROOT / "results" / "day1_manuscript"
NP_DIR = ROOT / "results" / "natphot2026"
FIGS = ROOT / "figures"

EV_PER_AU = 27.211386245988
OMEGA_400 = 0.11390838
T0_400 = 2.0 * math.pi / OMEGA_400
IP1_EV = 24.5874
IP2_EV = 54.4178
I0_EV = IP1_EV + IP2_EV
PEKERIS_AU = -2.903724377

# Consistent publication palette across all 4 figures
C = {
    "navy": "#1e3a8a",
    "blue": "#0284c7",
    "teal": "#0d9488",
    "green": "#059669",
    "amber": "#d97706",
    "orange": "#ea580c",
    "red": "#dc2626",
    "purple": "#7c3aed",
    "magenta": "#be185d",
    "slate": "#475569",
    "grey": "#94a3b8",
    "black": "#0f172a",
}

LEGEND_STYLE = dict(
    frameon=True,
    facecolor="#f8fafc",
    edgecolor="#cbd5e1",
    framealpha=0.98,
    fancybox=False,
)


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.labelsize": 13.8,
        "axes.titlesize": 13.8,
        "xtick.labelsize": 12.2,
        "ytick.labelsize": 12.2,
        "legend.fontsize": 10.0,
        "axes.linewidth": 1.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 4.8,
        "ytick.major.size": 4.8,
        "xtick.minor.size": 2.6,
        "ytick.minor.size": 2.6,
        "xtick.major.width": 0.95,
        "ytick.major.width": 0.95,
        "xtick.minor.width": 0.70,
        "ytick.minor.width": 0.70,
        "lines.linewidth": 1.85,
        "savefig.pad_inches": 0.0,
    })


def load_csv(path: Path) -> Dict[str, np.ndarray]:
    with path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) > 3:
        t0, t1 = float(rows[0]["t"]), float(rows[1]["t"])
        tm2, tm1 = float(rows[-2]["t"]), float(rows[-1]["t"])
        if (tm1 - tm2) < 0.9 * (t1 - t0):
            rows = rows[:-1]
    return {k: np.array([float(r[k]) for r in rows], dtype=np.float64) for k in rows[0]}


def hhg_hann2(t: np.ndarray, acc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    dt = float(t[1] - t[0])
    w = np.hanning(len(acc)) ** 2
    y = (acc - float(np.mean(acc))) * w
    nfft = 1 << (len(acc) * 4 - 1).bit_length()
    sp = np.abs(np.fft.rfft(y, n=nfft)) ** 2
    ev = 2.0 * math.pi * np.fft.rfftfreq(nfft, d=dt) * EV_PER_AU
    return ev, sp


def smooth_lin(ev: np.ndarray, sp: np.ndarray, sigma_ev: float = 2.0) -> np.ndarray:
    de = float(ev[1] - ev[0])
    half = max(1, int(round(3.5 * sigma_ev / de)))
    x = np.arange(-half, half + 1) * de
    k = np.exp(-0.5 * (x / sigma_ev) ** 2)
    k /= np.sum(k)
    return np.convolve(np.maximum(sp, 1e-30), k, mode="same")


def two_line_knee(ev: np.ndarray, logS: np.ndarray, e_min: float, e_max: float) -> float:
    """Continuous two-segment piecewise-linear fit on log10(S) in [e_min, e_max].
    Requires right-hand cutoff slope to steepen downward by at least 0.020 dec/eV."""
    m = (ev >= e_min) & (ev <= e_max)
    x, y = ev[m], logS[m]
    if len(x) < 12:
        return float("nan")
    best_sse = 1e99
    best_ek = float("nan")
    knots = np.linspace(e_min + 0.12 * (e_max - e_min), e_max - 0.15 * (e_max - e_min), 140)
    for ek in knots:
        u1 = np.minimum(x - ek, 0.0)
        u2 = np.maximum(x - ek, 0.0)
        X = np.column_stack([np.ones_like(x), u1, u2])
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        if coef[2] >= coef[1] - 0.020:
            continue
        sse = float(np.sum((y - X @ coef) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_ek = float(ek)
    return best_ek


def extract_unified_cutoffs(ev: np.ndarray, sp: np.ndarray, E0: float, floor_thr: float = 3e-15) -> dict:
    """Identical unified SER and DER cutoff extraction (mean +- uncertainty) for 3D and 1D."""
    Up = ((E0 ** 2) / (4.0 * OMEGA_400 ** 2)) * EV_PER_AU
    ref = float(np.max(sp[(ev >= 10.0) & (ev <= IP1_EV + 3.17 * Up)]))
    pn = sp / ref
    sers, ders = [], []
    for sig in (1.5, 2.0, 2.5):
        env = smooth_lin(ev, pn, sig)
        ls = np.log10(np.maximum(env, 1e-20))
        hi_valid = ev[(ev > I0_EV + 4.5 * Up) & (env < floor_thr)]
        e_floor = float(hi_valid[0]) if len(hi_valid) else I0_EV + 9.2 * Up
        for d_lo in (-0.3, 0.0, 0.3):
            ek_s = two_line_knee(ev, ls, IP1_EV + (1.0 + d_lo) * Up, min(IP1_EV + 4.8 * Up, IP2_EV + 3.0 * Up))
            e_d_lo = I0_EV + (3.8 + d_lo) * Up
            e_d_hi = min(e_floor, I0_EV + 9.2 * Up)
            ek_d = two_line_knee(ev, ls, e_d_lo, e_d_hi) if e_d_hi > e_d_lo + 1.8 * Up else float("nan")
            if not math.isnan(ek_s):
                sers.append(ek_s)
            if not math.isnan(ek_d):
                ders.append(ek_d)
    ser_mean = float(np.mean(sers))
    ser_unc = float(max(np.std(sers), 0.5 * (np.max(sers) - np.min(sers)), 0.3))
    der_mean = float(np.mean(ders))
    der_unc = float(max(np.std(ders), 0.5 * (np.max(ders) - np.min(ders)), 0.5))
    m_ser = (ev >= 20.0) & (ev <= IP1_EV + 3.17 * Up)
    m_der = (ev >= I0_EV + 4.3 * Up) & (ev <= I0_EV + 5.6 * Up)
    return {
        "Up_eV": Up,
        "ser_eV": ser_mean,
        "ser_unc_eV": ser_unc,
        "der_eV": der_mean,
        "der_unc_eV": der_unc,
        "der_over_Up": (der_mean - I0_EV) / Up,
        "ser_med": float(np.median(pn[m_ser])),
        "der_med": float(np.median(pn[m_der])),
        "der_over_ser": float(np.median(pn[m_der]) / np.median(pn[m_ser])),
        "ref": ref,
    }


def solve_exact_classical_8cyc(E0: float, n_cycles: int = 8) -> dict:
    """Exact simultaneous classical Newton trajectories x''(t) = -E_z(t) on the exact
    zero-area 8-cycle sin^2 electric-field pulse E_z(t) = E0 sin^2(pi t/Tp) cos(w t),
    using analytic antiderivatives A_z(t), X(t) and continuous branch interpolation
    onto a common return-time grid (zero bin dilation)."""
    Tp = n_cycles * T0_400
    w = OMEGA_400
    dw = 2.0 * math.pi / Tp
    wp, wm = w + dw, w - dw

    def Az(tt):
        return -E0 * (
            0.5 * np.sin(w * tt) / w
            - 0.25 * np.sin(wp * tt) / wp
            - 0.25 * np.sin(wm * tt) / wm
        )

    def Xint(tt):
        return E0 * (
            0.5 * (np.cos(w * tt) - 1.0) / (w * w)
            - 0.25 * (np.cos(wp * tt) - 1.0) / (wp * wp)
            - 0.25 * (np.cos(wm * tt) - 1.0) / (wm * wm)
        )

    N = n_cycles * 800
    dt = Tp / N
    t = np.linspace(0.0, Tp, N + 1)
    A_g = Az(t)
    X_g = Xint(t)
    Up_au = (E0 ** 2) / (4.0 * w ** 2)

    ret = {1: np.zeros(N + 1), 2: np.zeros(N + 1), 3: np.zeros(N + 1)}
    prev_tr = {1: None, 2: None, 3: None}
    prev_ek = {1: None, 2: None, 3: None}
    min_skip = max(8, int(round(0.04 * T0_400 / dt)))
    max_jump = 0.08 * T0_400

    for ib in range(1, N - min_skip - 3):
        i_start = ib + min_skip
        tb, Ab, Xb = t[ib], A_g[ib], X_g[ib]
        xs = (X_g[i_start:] - Xb) - Ab * (t[i_start:] - tb)
        cross = np.where((xs[:-1] * xs[1:] <= 0.0) & (np.abs(xs[:-1] - xs[1:]) > 1e-14))[0]
        found = {}
        for ord_idx, k in enumerate(cross[:3], start=1):
            ig = i_start + k
            tr = float(t[ig] + (abs(xs[k]) / (abs(xs[k]) + abs(xs[k + 1]))) * dt)
            for _ in range(4):
                fx = float((Xint(tr) - Xb) - Ab * (tr - tb))
                dfx = float(Az(tr) - Ab)
                if abs(dfx) > 1e-14:
                    tr -= fx / dfx
            if tr < tb or tr > Tp:
                continue
            vr = float(Az(tr) - Ab)
            found[ord_idx] = (tr, 0.5 * vr * vr)
        for o in (1, 2, 3):
            if o in found:
                tr, ek = found[o]
                if prev_tr[o] is not None and abs(tr - prev_tr[o]) < max_jump:
                    r0, r1 = (prev_tr[o], tr) if prev_tr[o] <= tr else (tr, prev_tr[o])
                    e0, e1 = (prev_ek[o], ek) if prev_tr[o] <= tr else (ek, prev_ek[o])
                    j0 = int(math.ceil(r0 / dt))
                    j1 = int(math.floor(r1 / dt))
                    if 0 <= j0 <= j1 <= N:
                        tg = t[j0:j1 + 1]
                        vals = e0 + (e1 - e0) * (tg - r0) / max(r1 - r0, 1e-15)
                        ret[o][j0:j1 + 1] = np.maximum(ret[o][j0:j1 + 1], vals)
                prev_tr[o], prev_ek[o] = tr, ek
            else:
                prev_tr[o], prev_ek[o] = None, None

    e1, e2, e3 = ret[1], ret[2], ret[3]
    c11 = np.where(e1 > 1e-8, 2.0 * e1, 0.0)
    c12 = np.where((e1 > 1e-8) & (e2 > 1e-8), e1 + e2, 0.0)
    c13 = np.where((e1 > 1e-8) & (e3 > 1e-8), e1 + e3, 0.0)
    return {
        "t_cyc": t / T0_400,
        "he_ser_eV": np.where(e1 > 1e-8, IP1_EV + e1 * EV_PER_AU, np.nan),
        "der_12_eV": np.where(c12 > 1e-8, I0_EV + c12 * EV_PER_AU, np.nan),
        "der_13_eV": np.where(c13 > 1e-8, I0_EV + c13 * EV_PER_AU, np.nan),
        "der_11_eV": np.where(c11 > 1e-8, I0_EV + c11 * EV_PER_AU, np.nan),
        "max_ser_Up": float(np.max(e1) / Up_au),
        "max_12_Up": float(np.max(c12) / Up_au),
        "max_13_Up": float(np.max(c13) / Up_au),
        "max_11_Up": float(np.max(c11) / Up_au),
    }


def exact_2e_sfa_caustic(Up_ev: float, family: str = "1+1") -> float:
    """Exact time-ordered monochromatic quantum 2e-SFA caustic Re(Omega_c) (in eV) where
    short and long complex saddle-point trajectories coalesce (det J(f1, f2, Omega) = 0)
    for He, assigning Ip^(1) to the earlier-born electron and Ip^(2) to the later-born electron."""
    r1, r2 = IP1_EV / Up_ev, IP2_EV / Up_ev
    guesses = {
        "1+1": (0.35 + 0.50j, 0.28 + 0.80j, 4.35 + 0.0j),
        "1+2": (-math.pi + 0.35 + 0.50j, 0.28 + 0.80j, 4.35 + 0.0j),
        "1+3": (-2.0 * math.pi + 0.35 + 0.50j, 0.28 + 0.80j, 4.35 + 0.0j),
    }

    def f1(a1, ar):
        k = -(np.cos(ar) - np.cos(a1)) / (ar - a1)
        return 2.0 * (k - np.sin(a1)) ** 2 + r1

    def f2(a2, ar):
        k = -(np.cos(ar) - np.cos(a2)) / (ar - a2)
        return 2.0 * (k - np.sin(a2)) ** 2 + r2

    def om_of(a1, a2, ar):
        k1 = -(np.cos(ar) - np.cos(a1)) / (ar - a1)
        k2 = -(np.cos(ar) - np.cos(a2)) / (ar - a2)
        return 2.0 * (k1 - np.sin(ar)) ** 2 + 2.0 * (k2 - np.sin(ar)) ** 2 + r1 + r2

    def res(z):
        a1, a2, ar = z
        eps = 1e-6
        M = np.zeros((3, 3), dtype=np.complex128)
        M[0, 0] = (f1(a1 + eps, ar) - f1(a1 - eps, ar)) / (2.0 * eps)
        M[0, 2] = (f1(a1, ar + eps) - f1(a1, ar - eps)) / (2.0 * eps)
        M[1, 1] = (f2(a2 + eps, ar) - f2(a2 - eps, ar)) / (2.0 * eps)
        M[1, 2] = (f2(a2, ar + eps) - f2(a2, ar - eps)) / (2.0 * eps)
        M[2, 0] = (om_of(a1 + eps, a2, ar) - om_of(a1 - eps, a2, ar)) / (2.0 * eps)
        M[2, 1] = (om_of(a1, a2 + eps, ar) - om_of(a1, a2 - eps, ar)) / (2.0 * eps)
        M[2, 2] = (om_of(a1, a2, ar + eps) - om_of(a1, a2, ar - eps)) / (2.0 * eps)
        return np.array([f1(a1, ar), f2(a2, ar), np.linalg.det(M)], dtype=np.complex128)

    z = np.array(guesses[family], dtype=np.complex128)
    for _ in range(40):
        fv = res(z)
        if np.max(np.abs(fv)) < 1e-11:
            break
        J = np.zeros((3, 3), dtype=np.complex128)
        for j in range(3):
            dz = np.zeros(3, dtype=np.complex128)
            dz[j] = 1e-6
            J[:, j] = (res(z + dz) - res(z - dz)) / 2e-6
        z -= np.linalg.solve(J, fv)
    if family in ("1+2", "1+3"):
        assert float(np.real(z[0])) < float(np.real(z[1])) < float(np.real(z[2]))
    return float(np.real(om_of(z[0], z[1], z[2])) * Up_ev)


def gabor_map(t: np.ndarray, acc: np.ndarray, sigma_t: float, max_ev: float = 310.0, n_t: int = 280):
    dt = float(t[1] - t[0])
    tc = np.linspace(t[0], t[-1], n_t)
    nfft = 1 << (len(acc) * 2 - 1).bit_length()
    ev = 2.0 * math.pi * np.fft.rfftfreq(nfft, d=dt) * EV_PER_AU
    m = ev <= max_ev
    a0 = acc - float(np.mean(acc))
    S = np.zeros((int(np.sum(m)), n_t), dtype=np.float64)
    for j, c in enumerate(tc):
        S[:, j] = np.abs(np.fft.rfft(a0 * np.exp(-0.5 * ((t - c) / sigma_t) ** 2), n=nfft)[m]) ** 2
    S /= max(float(np.max(S)), 1e-30)
    return tc / T0_400, ev[m], np.log10(np.maximum(S, 1e-16))


def add_panel_letters(fig: plt.Figure, x1: float = 0.015, x2: float = 0.505,
                      y1: float = 0.984, y2: float = 0.498) -> None:
    fig.text(x1, y1, "(a)", fontsize=15.5, fontweight="bold", va="top", ha="left")
    fig.text(x2, y1, "(b)", fontsize=15.5, fontweight="bold", va="top", ha="left")
    fig.text(x1, y2, "(c)", fontsize=15.5, fontweight="bold", va="top", ha="left")
    fig.text(x2, y2, "(d)", fontsize=15.5, fontweight="bold", va="top", ha="left")


# ============================================================================
# FIGURE 1: Methodology Benchmarks & Many-Core Scaling (Sec. II)
# ============================================================================
def make_fig1_methodology_benchmarks() -> Path:
    np_sum = json.loads((NP_DIR / "natphot2026_study_summary.json").read_text())
    f11 = json.loads((REAL_DIR / "fig11_live_3d_audit.json").read_text())

    fig = plt.figure(figsize=(10.0, 8.40))
    # Strict 0.00 pt aligned 2x2 axes grid
    ax_a = fig.add_axes([0.095, 0.560, 0.355, 0.255])
    ax_b = fig.add_axes([0.585, 0.560, 0.375, 0.255])
    ax_c = fig.add_axes([0.095, 0.112, 0.375, 0.265])
    ax_d = fig.add_axes([0.585, 0.112, 0.375, 0.265])

    # ---- (a) 3D+3D He ground-state convergence (l_max and dr) with synced right meV axis ----
    l_sw = np_sum["he3d_gs_lmax_sweep"]
    dr_sw = np_sum["he3d_gs_dr_sweep"]
    l_x = np.array([r["lmax"] for r in l_sw], dtype=float)
    l_e = np.array([r["energy"] for r in l_sw], dtype=float)
    dr_x = np.array([r["dr"] for r in dr_sw], dtype=float)
    dr_e = np.array([r["energy"] for r in dr_sw], dtype=float)

    # Plot both on normalized bottom axis? Better: clean split x-axis using twin top axis for dr!
    ax_a.axhline(PEKERIS_AU, color=C["black"], ls="--", lw=1.4, zorder=2,
                 label=r"Exact Pekeris ($-2.90372\,\mathrm{a.u.}$)")
    h_l, = ax_a.plot(l_x, l_e, "o-", color=C["navy"], lw=2.0, ms=5.8, zorder=5,
                     label=r"$l_{\max}$ sweep ($\Delta r=0.10$, bottom)")
    ax_a.set_xlim(-0.3, 5.3)
    ax_a.set_ylim(-2.918, -2.874)
    ax_a.set_xticks([0, 1, 2, 3, 4, 5])
    ax_a.set_xlabel(r"Angular cutoff $l_{\max}$", labelpad=3.5)
    ax_a.set_ylabel(r"Ground-state energy $E_0$ (a.u.)", labelpad=4.0)
    ax_a.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    ax_at = ax_a.twiny()
    h_dr, = ax_at.plot(dr_x, dr_e, "s--", color=C["orange"], mfc="white", mew=1.5, lw=1.8, ms=5.6, zorder=4,
                       label=r"$\Delta r$ sweep ($l_{\max}=3$, top)")
    ax_at.set_xlim(0.215, 0.065)  # decreasing dr left -> right matches refining l_max!
    ax_at.set_xticks([0.20, 0.16, 0.12, 0.08])
    ax_at.set_xlabel(r"Radial spacing $\Delta r$ (a.u.)", color=C["orange"], fontsize=12.4, labelpad=4.0)
    ax_at.tick_params(axis="x", colors=C["orange"], labelsize=11.4)

    def au_to_mev(e):
        return (np.asarray(e) - PEKERIS_AU) * EV_PER_AU * 1000.0

    def mev_to_au(m):
        return PEKERIS_AU + np.asarray(m) / (EV_PER_AU * 1000.0)

    sec_ay = ax_a.secondary_yaxis("right", functions=(au_to_mev, mev_to_au))
    sec_ay.set_yticks([-300, 0, 300, 600])
    sec_ay.set_ylabel(r"$\Delta E$ (meV)", color=C["slate"], fontsize=12.4, labelpad=3.5)
    sec_ay.tick_params(axis="y", colors=C["slate"], labelsize=11.4, direction="in")

    h_pek = ax_a.get_legend_handles_labels()[0][0]
    leg_a = ax_a.legend(
        [h_l, h_dr, h_pek],
        [r"$l_{\max}$ ($\Delta r=0.10$)", r"$\Delta r$ ($l_{\max}=3$, top)", r"Pekeris limit"],
        loc="lower left", bbox_to_anchor=(0.0, 1.24, 1.0, 0.24), mode="expand",
        ncol=2, fontsize=10.0, handlelength=1.40, handletextpad=0.26,
        columnspacing=0.36, borderpad=0.26, labelspacing=0.18, **LEGEND_STYLE,
    )
    leg_a.get_frame().set_linewidth(0.85)

    # ---- (b) Sparse O(N_chan) Chebyshev dipole vs Dense O(N_chan^3) CN LU ----
    sb = np_sum["sparse_dipole_benchmark"]
    nc = np.array([r["n_chan"] for r in sb], dtype=float)
    t_dn = np.array([r["dense_dipole_ms_per_step"] for r in sb], dtype=float)
    t_sp = np.array([r["sparse_dipole_ms_per_step"] for r in sb], dtype=float)
    t_dn_tot = np.array([r["dense_total_ms_per_step"] for r in sb], dtype=float)
    t_sp_tot = np.array([r["sparse_total_ms_per_step"] for r in sb], dtype=float)

    ax_b.loglog(nc, t_dn, "s--", color=C["red"], lw=1.9, ms=5.6, label=r"Dense LU ($O(N_{\mathrm{ch}}^3)$)")
    ax_b.loglog(nc, t_sp, "o-", color=C["blue"], lw=2.0, ms=5.8, label=r"Sparse Cheb. ($O(N_{\mathrm{ch}})$)")
    ax_b.loglog(nc, t_dn_tot, "^:", color=C["amber"], lw=1.6, ms=5.2, mfc="white", mew=1.4, label=r"Dense total step")
    ax_b.loglog(nc, t_sp_tot, "D-", color=C["teal"], lw=1.8, ms=5.2, label=r"Sparse total step")
    ax_b.set_xlim(9.0, 125.0)
    ax_b.set_ylim(0.45, 250.0)
    ax_b.set_xticks([10, 20, 50, 100])
    ax_b.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax_b.set_xlabel(r"Coupled angular channels $N_{\mathrm{chan}}$", labelpad=3.5)
    ax_b.set_ylabel(r"Runtime per step (ms)", labelpad=4.0)
    ax_b.tick_params(top=True, right=True, which="both")
    ax_b.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    leg_b = ax_b.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.24, 1.0, 0.24), mode="expand",
        ncol=2, fontsize=10.0, handlelength=1.35, handletextpad=0.24,
        columnspacing=0.34, borderpad=0.26, labelspacing=0.18, **LEGEND_STYLE,
    )
    leg_b.get_frame().set_linewidth(0.85)

    # ---- (c) Many-core strong scaling (576 -> 2,304 cores) ----
    sc = f11["scaling_summary"]
    cores_2t = np.array([576, 1152, 2304], dtype=float)
    cores_1t = np.array([1152, 2304], dtype=float)
    t52_1n = sc["Nr480_52ch_2trans"]["1N_576c"]["ms_per_step"]
    t88_1n = sc["Nr320_88ch_2trans"]["1N_576c"]["ms_per_step"]
    sp52_2t = [t52_1n / sc["Nr480_52ch_2trans"][k]["ms_per_step"] for k in ("1N_576c", "2N_1152c", "4N_2304c")]
    sp52_1t = [t52_1n / sc["Nr480_52ch_1trans"][k]["ms_per_step"] for k in ("2N_1152c", "4N_2304c")]
    sp88_2t = [t88_1n / sc["Nr320_88ch_2trans"][k]["ms_per_step"] for k in ("1N_576c", "2N_1152c", "4N_2304c")]
    sp88_1t = [t88_1n / sc["Nr320_88ch_1trans"][k]["ms_per_step"] for k in ("2N_1152c", "4N_2304c")]

    ax_c.plot([576, 2304], [1.0, 4.0], ":", color=C["slate"], lw=1.45, label=r"Ideal linear")
    ax_c.plot(cores_2t, sp52_2t, "s--", color=C["blue"], lw=1.8, ms=5.5, mfc="white", mew=1.5,
              label=r"52-ch 2-tr.")
    ax_c.plot(cores_1t, sp52_1t, "s-", color=C["navy"], lw=2.1, ms=6.0,
              label=r"52-ch 1-tr.")
    ax_c.plot(cores_2t, sp88_2t, "o--", color=C["orange"], lw=1.8, ms=5.5, mfc="white", mew=1.5,
              label=r"88-ch 2-tr.")
    ax_c.plot(cores_1t, sp88_1t, "o-", color=C["red"], lw=2.1, ms=6.0,
              label=r"88-ch 1-tr.")
    ax_c.set_xlim(450, 2450)
    ax_c.set_ylim(0.7, 5.9)
    ax_c.set_xticks([576, 1152, 2304])
    ax_c.set_xticklabels(["576\n(1N)", "1,152\n(2N)", "2,304\n(4N)"])
    ax_c.set_xlabel(r"Total CPU cores (compute nodes)", labelpad=3.5)
    ax_c.set_ylabel(r"Speedup vs. 1-node baseline", labelpad=4.0)
    ax_c.tick_params(top=True, right=True)
    ax_c.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    leg_c = ax_c.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.24), mode="expand",
        ncol=3, fontsize=9.8, handlelength=1.20, handletextpad=0.20,
        columnspacing=0.28, borderpad=0.26, labelspacing=0.18, **LEGEND_STYLE,
    )
    leg_c.get_frame().set_linewidth(0.85)

    # ---- (d) Per-step wall-time breakdown (52-ch, 12.0M elements) ----
    # Note: 40 steps in Nr480_52ch runs! Convert total ms -> ms/step cleanly
    bars_cfg = [
        ("1N\n2-tr.", sc["Nr480_52ch_2trans"]["1N_576c"], 40.0),
        ("2N\n2-tr.", sc["Nr480_52ch_2trans"]["2N_1152c"], 40.0),
        ("2N\n1-tr.", sc["Nr480_52ch_1trans"]["2N_1152c"], 40.0),
        ("4N\n2-tr.", sc["Nr480_52ch_2trans"]["4N_2304c"], 40.0),
        ("4N\n1-tr.", sc["Nr480_52ch_1trans"]["4N_2304c"], 40.0),
    ]
    x_pos = np.arange(len(bars_cfg))
    v_tr = np.array([d["transpose_ms"] / nst for _, d, nst in bars_cfg])
    v_ee = np.array([d["vee_ms"] / nst for _, d, nst in bars_cfg])
    v_dp = np.array([d["dipole_ms"] / nst for _, d, nst in bars_cfg])
    v_r12 = np.array([d["r12_ms"] / nst for _, d, nst in bars_cfg])

    bw = 0.56
    ax_d.bar(x_pos, v_tr, bw, color=C["red"], alpha=0.86, label=r"Global transpose")
    ax_d.bar(x_pos, v_ee, bw, bottom=v_tr, color=C["blue"], alpha=0.88, label=r"$V_{ee}$ multipole")
    ax_d.bar(x_pos, v_dp, bw, bottom=v_tr + v_ee, color=C["amber"], alpha=0.90, label=r"Sparse dipole")
    ax_d.bar(x_pos, v_r12, bw, bottom=v_tr + v_ee + v_dp, color=C["teal"], alpha=0.90, label=r"Radial ADI sweeps")

    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels([lbl for lbl, _, _ in bars_cfg], fontsize=11.4)
    ax_d.set_ylim(0.0, 50.0)
    ax_d.set_xlabel(r"Node count and transpose scheme", labelpad=3.5)
    ax_d.set_ylabel(r"Time per step (ms)", labelpad=4.0)
    ax_d.tick_params(top=True, right=True)
    ax_d.grid(True, axis="y", which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    leg_d = ax_d.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.24), mode="expand",
        ncol=2, fontsize=10.0, handlelength=1.35, handletextpad=0.26,
        columnspacing=0.36, borderpad=0.26, labelspacing=0.18, **LEGEND_STYLE,
    )
    leg_d.get_frame().set_linewidth(0.85)

    add_panel_letters(fig, x1=0.015, x2=0.505, y1=0.985, y2=0.498)
    pdf_p = FIGS / "fig1_methodology_benchmarks.pdf"
    png_p = FIGS / "fig1_methodology_benchmarks.png"
    fig.savefig(pdf_p)
    fig.savefig(png_p, dpi=220)
    plt.close(fig)
    return pdf_p


# ============================================================================
# FIGURE 2: Exact 3D+3D DER Correlation Dissection & Convergence (Sec. III A)
# ============================================================================
def make_fig2_3d_dissection_convergence() -> Tuple[Path, dict]:
    fig = plt.figure(figsize=(10.0, 8.40))
    ax_a = fig.add_axes([0.095, 0.556, 0.380, 0.278])
    ax_b = fig.add_axes([0.585, 0.556, 0.380, 0.278])
    ax_c = fig.add_axes([0.095, 0.082, 0.380, 0.278])
    ax_d = fig.add_axes([0.585, 0.082, 0.380, 0.278])

    def load_spec(path: Path, col: str = "acc_z"):
        d = load_csv(path)
        c = col if col in d else ("acc_z" if "acc_z" in d else "a_z")
        return hhg_hann2(d["t"], d[c])

    # Load I=0.90 runs
    ev_090_f, sp_090_f = load_spec(CLEAN_DIR / "he3d_52ch_I090_full.csv")
    ev_090_k, sp_090_k = load_spec(CLEAN_DIR / "he3d_52ch_I090_kmax0.csv")
    ev_090_v, sp_090_v = load_spec(CLEAN_DIR / "he3d_52ch_I090_vee0.csv")
    ev_090_s, sp_090_s = load_spec(CLEAN_DIR / "he3d_sae_I090.csv", "a_z")
    ev_090_88, sp_090_88 = load_spec(CONV_DIR / "he3d_88ch_I090_full.csv")
    ev_090_dr, sp_090_dr = load_spec(CONV_DIR / "he3d_52ch_I090_dr128.csv")

    Up_090 = ((0.16 ** 2) / (4.0 * OMEGA_400 ** 2)) * EV_PER_AU
    ref_090 = float(np.max(sp_090_f[(ev_090_f >= 10.0) & (ev_090_f <= IP1_EV + 3.17 * Up_090)]))

    # Load I=1.50 runs
    ev_150_f, sp_150_f = load_spec(HIGHI_DIR / "he3d_52ch_I150_full.csv")
    ev_150_v, sp_150_v = load_spec(HIGHI_DIR / "he3d_52ch_I150_vee0.csv")
    ev_150_s, sp_150_s = load_spec(HIGHI_DIR / "he3d_sae_I150.csv", "a_z")
    ev_150_88, sp_150_88 = load_spec(CONV_DIR / "he3d_88ch_I150_full.csv")

    Up_150 = ((0.206741 ** 2) / (4.0 * OMEGA_400 ** 2)) * EV_PER_AU
    ref_150 = float(np.max(sp_150_f[(ev_150_f >= 10.0) & (ev_150_f <= IP1_EV + 3.17 * Up_150)]))

    def style_ax(ax, xlim, ylim=(1e-17, 10.0), xstep=50):
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.xaxis.set_major_locator(mticker.MultipleLocator(xstep))
        ax.xaxis.set_minor_locator(mticker.MultipleLocator(xstep / 5))
        ax.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1e0])
        ax.tick_params(top=True, right=True, which="both")
        ax.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)
        ax.set_xlabel(r"Photon energy $\hbar\Omega$ (eV)", labelpad=3.5)
        ax.set_ylabel(r"Normalized yield $S/S_{\max}$", labelpad=4.0)

    # ---- (a) 4-way dissection at I=0.90 ----
    m0 = (ev_090_f >= 10.0) & (ev_090_f <= 220.0)
    ax_a.semilogy(ev_090_f[m0], np.maximum(smooth_lin(ev_090_f, sp_090_f / ref_090, 1.6)[m0], 1e-19),
                  color=C["navy"], lw=2.0, zorder=6, label=r"Full 3D+3D ($V_{ee}=1$)")
    ax_a.semilogy(ev_090_k[m0], np.maximum(smooth_lin(ev_090_k, sp_090_k / ref_090, 1.6)[m0], 1e-19),
                  color=C["green"], lw=1.7, zorder=5, label=r"Radial only ($K_{\max}=0$)")
    ax_a.semilogy(ev_090_v[m0], np.maximum(smooth_lin(ev_090_v, sp_090_v / ref_090, 1.6)[m0], 1e-19),
                  "--", color=C["orange"], lw=1.7, zorder=4, label=r"Uncorrelated ($V_{ee}=0$)")
    ax_a.semilogy(ev_090_s[m0], np.maximum(smooth_lin(ev_090_s, sp_090_s / ref_090, 1.6)[m0], 1e-19),
                  ":", color=C["slate"], lw=1.55, zorder=3, label="3D Tong\u2013Lin SAE")
    ax_a.axvline(IP1_EV + 3.17 * Up_090, color=C["blue"], ls=":", lw=1.25, label=r"SER ($3.17U_{\mathrm{p}}$)")
    ax_a.axvline(I0_EV + 5.55 * Up_090, color=C["red"], ls="--", lw=1.25, label=r"DER $1+3$ ($5.55U_{\mathrm{p}}$)")
    style_ax(ax_a, (10.0, 220.0), xstep=50)
    ax_a.text(0.968, 0.942, "$I = 0.90\\times 10^{15}$\n$\\mathrm{W/cm^2}$",
              transform=ax_a.transAxes, ha="right", va="top", fontsize=10.5,
              color=C["black"], linespacing=1.12)
    leg_a = ax_a.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.25), mode="expand",
        ncol=2, fontsize=9.8, handlelength=1.25, handletextpad=0.22,
        columnspacing=0.28, borderpad=0.24, labelspacing=0.16, **LEGEND_STYLE,
    )
    leg_a.get_frame().set_linewidth(0.85)

    # ---- (b) 3-way dissection at I=1.50 ----
    m1 = (ev_150_f >= 10.0) & (ev_150_f <= 300.0)
    ax_b.semilogy(ev_150_f[m1], np.maximum(smooth_lin(ev_150_f, sp_150_f / ref_150, 1.8)[m1], 1e-19),
                  color=C["navy"], lw=2.0, zorder=6, label=r"Full 3D+3D ($V_{ee}=1$)")
    ax_b.semilogy(ev_150_v[m1], np.maximum(smooth_lin(ev_150_v, sp_150_v / ref_150, 1.8)[m1], 1e-19),
                  "--", color=C["orange"], lw=1.7, zorder=4, label=r"Uncorrelated ($V_{ee}=0$)")
    ax_b.semilogy(ev_150_s[m1], np.maximum(smooth_lin(ev_150_s, sp_150_s / ref_150, 1.8)[m1], 1e-19),
                  ":", color=C["slate"], lw=1.55, zorder=3, label="3D Tong\u2013Lin SAE")
    ax_b.axvline(IP1_EV + 3.17 * Up_150, color=C["blue"], ls=":", lw=1.25, label=r"SER ($3.17U_{\mathrm{p}}$)")
    ax_b.axvline(I0_EV + 5.55 * Up_150, color=C["red"], ls="--", lw=1.25, label=r"DER $1+3$ ($5.55U_{\mathrm{p}}$)")
    ax_b.axvline(I0_EV + 6.35 * Up_150, color=C["purple"], ls="-.", lw=1.25, label=r"DER $1+1$ ($6.35U_{\mathrm{p}}$)")
    style_ax(ax_b, (10.0, 300.0), xstep=60)
    ax_b.text(0.968, 0.942, "$I = 1.50\\times 10^{15}$\n$\\mathrm{W/cm^2}$",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=10.5,
              color=C["black"], linespacing=1.12)
    leg_b = ax_b.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.25), mode="expand",
        ncol=2, fontsize=9.8, handlelength=1.25, handletextpad=0.22,
        columnspacing=0.28, borderpad=0.24, labelspacing=0.16, **LEGEND_STYLE,
    )
    leg_b.get_frame().set_linewidth(0.85)

    # ---- (c) Three-way convergence at I=0.90 (all plotted curves in legend) ----
    ax_c.semilogy(ev_090_f[m0], np.maximum(smooth_lin(ev_090_f, sp_090_f / ref_090, 1.8)[m0], 1e-19),
                  color=C["navy"], lw=2.0, zorder=5, label=r"52-ch ($\Delta r=0.16$)")
    ax_c.semilogy(ev_090_88[m0], np.maximum(smooth_lin(ev_090_88, sp_090_88 / ref_090, 1.8)[m0], 1e-19),
                  "--", color=C["red"], lw=1.8, zorder=6, label=r"88-ch ($l_{\max}=5,L_{\max}=8$)")
    ax_c.semilogy(ev_090_dr[m0], np.maximum(smooth_lin(ev_090_dr, sp_090_dr / ref_090, 1.8)[m0], 1e-19),
                  "-.", color=C["teal"], lw=1.75, zorder=4, label=r"52-ch ($\Delta r=0.128$)")
    ax_c.axvline(I0_EV + 5.55 * Up_090, color=C["amber"], ls=":", lw=1.35, label=r"DER $1+3$ ($5.55U_{\mathrm{p}}$)")
    style_ax(ax_c, (10.0, 220.0), xstep=50)
    ax_c.text(0.968, 0.942, "$I = 0.90\\times 10^{15}$\n$\\mathrm{W/cm^2}$",
              transform=ax_c.transAxes, ha="right", va="top", fontsize=10.5,
              color=C["black"], linespacing=1.12)
    leg_c = ax_c.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.25), mode="expand",
        ncol=2, fontsize=9.8, handlelength=1.25, handletextpad=0.22,
        columnspacing=0.28, borderpad=0.24, labelspacing=0.18, **LEGEND_STYLE,
    )
    leg_c.get_frame().set_linewidth(0.85)

    # ---- (d) Angular convergence at I=1.50 (52-ch vs 88-ch, 29.2M elements) ----
    ax_d.semilogy(ev_150_f[m1], np.maximum(smooth_lin(ev_150_f, sp_150_f / ref_150, 1.8)[m1], 1e-19),
                  color=C["navy"], lw=2.0, zorder=5, label=r"52-ch ($1.73\times 10^7$)")
    ax_d.semilogy(ev_150_88[m1], np.maximum(smooth_lin(ev_150_88, sp_150_88 / ref_150, 1.8)[m1], 1e-19),
                  "--", color=C["red"], lw=1.85, zorder=6, label=r"88-ch ($2.92\times 10^7$)")
    ax_d.axvline(I0_EV + 5.55 * Up_150, color=C["amber"], ls=":", lw=1.35, label=r"DER $1+3$ ($5.55U_{\mathrm{p}}$)")
    ax_d.axvline(I0_EV + 6.35 * Up_150, color=C["purple"], ls="-.", lw=1.25, label=r"DER $1+1$ ($6.35U_{\mathrm{p}}$)")
    style_ax(ax_d, (10.0, 300.0), xstep=60)
    ax_d.text(0.968, 0.942, "$I = 1.50\\times 10^{15}$\n$\\mathrm{W/cm^2}$",
              transform=ax_d.transAxes, ha="right", va="top", fontsize=10.5,
              color=C["black"], linespacing=1.12)
    leg_d = ax_d.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.25), mode="expand",
        ncol=2, fontsize=9.8, handlelength=1.25, handletextpad=0.22,
        columnspacing=0.28, borderpad=0.24, labelspacing=0.18, **LEGEND_STYLE,
    )
    leg_d.get_frame().set_linewidth(0.85)

    add_panel_letters(fig, x1=0.015, x2=0.505, y1=0.984, y2=0.498)
    pdf_p = FIGS / "fig2_3d_der_dissection_convergence.pdf"
    png_p = FIGS / "fig2_3d_der_dissection_convergence.png"
    fig.savefig(pdf_p)
    fig.savefig(png_p, dpi=220)
    plt.close(fig)

    # Exact band-enhancement ratios in [4.3, 5.6] Up for summary
    def band_ratio(ev_a, sp_a, ev_b, sp_b, Up):
        m = (ev_a >= I0_EV + 4.3 * Up) & (ev_a <= I0_EV + 5.6 * Up)
        return float(np.mean(sp_a[m]) / np.mean(sp_b[m]))

    stats = {
        "I090_full_over_vee0": band_ratio(ev_090_f, sp_090_f, ev_090_v, sp_090_v, Up_090),
        "I090_kmax0_over_full": band_ratio(ev_090_k, sp_090_k, ev_090_f, sp_090_f, Up_090),
        "I090_full_over_sae": band_ratio(ev_090_f, sp_090_f, ev_090_s, sp_090_s, Up_090),
        "I150_full_over_vee0": band_ratio(ev_150_f, sp_150_f, ev_150_v, sp_150_v, Up_150),
        "I150_full_over_sae": band_ratio(ev_150_f, sp_150_f, ev_150_s, sp_150_s, Up_150),
    }
    return pdf_p, stats


# ============================================================================
# FIGURE 3: 3D Intensity Scaling, Unified Cutoffs & High-Res Gabor (Sec. III B)
# ============================================================================
def make_fig3_cutoffs_and_gabor(cut_table: dict) -> Path:
    fig = plt.figure(figsize=(10.0, 8.40))
    ax_a = fig.add_axes([0.095, 0.556, 0.380, 0.278])
    ax_b = fig.add_axes([0.585, 0.556, 0.380, 0.278])
    ax_c = fig.add_axes([0.095, 0.082, 0.340, 0.278])
    cax_c = fig.add_axes([0.443, 0.082, 0.015, 0.278])
    ax_d = fig.add_axes([0.585, 0.082, 0.340, 0.278])
    cax_d = fig.add_axes([0.933, 0.082, 0.015, 0.278])

    # ---- (a) 3D+3D three-intensity HHG spectra ----
    runs_3d = [
        (0.90, 0.160000, CLEAN_DIR / "he3d_52ch_I090_full.csv", C["green"], r"$I=0.90$ (52-ch)"),
        (1.50, 0.206741, HIGHI_DIR / "he3d_52ch_I150_full.csv", C["blue"], r"$I=1.50$ (52-ch)"),
        (1.50, 0.206741, CONV_DIR / "he3d_88ch_I150_full.csv", C["cyan"] if "cyan" in C else C["teal"], r"$I=1.50$ (88-ch)"),
        (2.00, 0.238724, I200_DIR / "he3d_52ch_I200_full.csv", C["red"], r"$I=2.00$ (52-ch)"),
    ]
    for I15, E0, p, col, lbl in runs_3d:
        d = load_csv(p)
        ev, sp = hhg_hann2(d["t"], d["acc_z"])
        Up = ((E0 ** 2) / (4.0 * OMEGA_400 ** 2)) * EV_PER_AU
        ref = float(np.max(sp[(ev >= 10.0) & (ev <= IP1_EV + 3.17 * Up)]))
        ls = "--" if "88-ch" in lbl else "-"
        m = (ev >= 10.0) & (ev <= 360.0)
        ax_a.semilogy(ev[m], np.maximum(smooth_lin(ev, sp / ref, 2.0)[m], 1e-18),
                      ls=ls, color=col, lw=1.9, label=lbl)
        if "88-ch" not in lbl:
            ax_a.axvline(I0_EV + 5.55 * Up, color=col, ls=":", lw=1.2, alpha=0.85)
            ax_a.axvline(exact_2e_sfa_caustic(Up, "1+1"), color=col, ls="-.", lw=1.15, alpha=0.75)
    # Add clean legend entries explaining dotted 1+3 and dash-dot quantum 1+1 SFA markers
    ax_a.plot([], [], ":", color=C["slate"], lw=1.3, label=r"$I_0+5.55U_{\mathrm{p}}$ ($1+3$)")
    ax_a.plot([], [], "-.", color=C["slate"], lw=1.25, label=r"Quantum $1+1$ (SFA)")
    ax_a.set_xlim(10.0, 360.0)
    ax_a.set_ylim(1e-16, 10.0)
    ax_a.xaxis.set_major_locator(mticker.MultipleLocator(70))
    ax_a.xaxis.set_minor_locator(mticker.MultipleLocator(14))
    ax_a.set_yticks([1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1e0])
    ax_a.set_xlabel(r"Photon energy $\hbar\Omega$ (eV)", labelpad=3.5)
    ax_a.set_ylabel(r"Normalized yield $S/S_{\max}$", labelpad=4.0)
    ax_a.tick_params(top=True, right=True, which="both")
    ax_a.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)
    leg_a = ax_a.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.25), mode="expand",
        ncol=2, fontsize=9.8, handlelength=1.25, handletextpad=0.22,
        columnspacing=0.28, borderpad=0.24, labelspacing=0.16, **LEGEND_STYLE,
    )
    leg_a.get_frame().set_linewidth(0.85)

    # ---- (b) Unified SER vs DER cutoffs (3D+3D, 1D+1D, Exp., Classical + Quantum 1+1 SFA) ----
    ser_grid = np.linspace(55.0, 175.0, 48)
    up_grid = (ser_grid - IP1_EV) / 3.173
    sfa11_grid = np.array([exact_2e_sfa_caustic(float(u), "1+1") for u in up_grid])
    ax_b.plot(ser_grid, I0_EV + 4.70 * up_grid, "--", color=C["green"], lw=1.45, label=r"$1+2$ ($4.70U_{\mathrm{p}}$)")
    ax_b.plot(ser_grid, I0_EV + 5.55 * up_grid, "-", color=C["orange"], lw=1.75, label=r"$1+3$ ($5.55U_{\mathrm{p}}$)")
    ax_b.plot(ser_grid, I0_EV + 6.35 * up_grid, "-.", color=C["purple"], lw=1.45, label=r"$1+1$ ($6.35U_{\mathrm{p}}$)")
    ax_b.plot(ser_grid, sfa11_grid, ":", color=C["magenta"], lw=1.95, zorder=4, label=r"SFA $1+1$")

    # Wang et al. Nature Photonics 2026 Fig. 3c / Fig. S8 experimental SER vs DER points
    exp_ser = np.array([110.0, 120.0, 140.0])
    exp_der = np.array([210.0, 250.0, 280.0])
    exp_err = np.array([8.0, 8.0, 8.0])
    ax_b.errorbar(exp_ser, exp_der, yerr=exp_err, fmt="^", color=C["black"], ms=6.2,
                  capsize=2.8, elinewidth=1.2, zorder=6, label="Wang et al.")

    # 1D+1D unified cutoffs (plotted vs classical SER = Ip1 + 3.17 Up so intensities align directly!)
    d1_keys = ["1D_I090", "1D_I150", "1D_I200", "1D_I225", "1D_I300"]
    x1 = [IP1_EV + 3.173 * cut_table[k]["Up_eV"] for k in d1_keys]
    y1 = [cut_table[k]["der_eV"] for k in d1_keys]
    e1 = [cut_table[k]["der_unc_eV"] for k in d1_keys]
    ax_b.errorbar(x1, y1, yerr=e1, fmt="s", color=C["red"], mfc="white", mew=1.5, ms=5.8,
                  capsize=2.6, elinewidth=1.2, zorder=5, label=r"1D+1D")

    # 3D+3D unified cutoffs: 52-ch (0.90, 1.50, 2.00) and converged 88-ch (0.90, 1.50)
    d3_keys = ["3D_52ch_I090", "3D_52ch_I150", "3D_52ch_I200"]
    x3 = [IP1_EV + 3.173 * cut_table[k]["Up_eV"] for k in d3_keys]
    y3 = [cut_table[k]["der_eV"] for k in d3_keys]
    e3 = [cut_table[k]["der_unc_eV"] for k in d3_keys]
    ax_b.errorbar(x3, y3, yerr=e3, fmt="o", color=C["navy"], ms=6.0,
                  capsize=2.8, elinewidth=1.25, zorder=7, label=r"3D (52-ch)")

    d3_88_keys = ["3D_88ch_I090", "3D_88ch_I150"]
    x3_88 = [IP1_EV + 3.173 * cut_table[k]["Up_eV"] for k in d3_88_keys]
    y3_88 = [cut_table[k]["der_eV"] for k in d3_88_keys]
    e3_88 = [cut_table[k]["der_unc_eV"] for k in d3_88_keys]
    ax_b.errorbar(x3_88, y3_88, yerr=e3_88, fmt="D", color=C["teal"], mec=C["black"], mew=0.8, ms=6.2,
                  capsize=2.6, elinewidth=1.25, zorder=8, label=r"3D (88-ch)")

    ax_b.set_xlim(60.0, 174.0)
    ax_b.set_ylim(130.0, 345.0)
    ax_b.xaxis.set_major_locator(mticker.MultipleLocator(25))
    ax_b.yaxis.set_major_locator(mticker.MultipleLocator(50))
    ax_b.set_xlabel(r"SER cutoff $I_{\mathrm{p}}^{(1)}+3.17\,U_{\mathrm{p}}$ (eV)", labelpad=3.5)
    ax_b.set_ylabel(r"DER cutoff (eV)", labelpad=4.0)
    ax_b.tick_params(top=True, right=True, which="both")
    ax_b.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)
    leg_b = ax_b.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.25), mode="expand",
        ncol=3, fontsize=9.6, handlelength=1.10, handletextpad=0.18,
        columnspacing=0.24, borderpad=0.24, labelspacing=0.16, **LEGEND_STYLE,
    )
    leg_b.get_frame().set_linewidth(0.85)

    # ---- (c) High-res 3D+3D Gabor at I=2.00 & (d) High-res 1D+1D Gabor at I=2.00 ----
    sigma_gabor = 1.0 / (3.0 * OMEGA_400)  # 2.926 a.u. = 0.0531 T_0 (standard HHG resolution!)
    sc200 = solve_exact_classical_8cyc(0.238724, n_cycles=8)

    d3_200 = load_csv(I200_DIR / "he3d_52ch_I200_full.csv")
    tc3, ev3, Z3 = gabor_map(d3_200["t"], d3_200["acc_z"], sigma_gabor, max_ev=315.0)

    d1_200 = load_csv(DAY1_DIR / "he1d_400nm_I200.csv")
    tc1, ev1, Z1 = gabor_map(d1_200["t"], d1_200["acc"], sigma_gabor, max_ev=315.0)

    # Vivid colors legible on BOTH inferno map AND standardized light legend box
    for ax_g, cax_g, tc, ev_g, Z, vmin_g, cb_lbl in [
        (ax_c, cax_c, tc3, ev3, Z3, -11.5, r"$\log_{10} S_{\mathrm{3D}}$"),
        (ax_d, cax_d, tc1, ev1, Z1, -13.5, r"$\log_{10} S_{\mathrm{1D}}$"),
    ]:
        pcm = ax_g.pcolormesh(tc, ev_g, Z, cmap="inferno", vmin=vmin_g, vmax=-0.5, shading="auto", rasterized=True)
        h1, = ax_g.plot(sc200["t_cyc"], sc200["he_ser_eV"], color="#0ea5e9", lw=1.6, label=r"SER ($3.17U_{\mathrm{p}}$)")
        h2, = ax_g.plot(sc200["t_cyc"], sc200["der_12_eV"], "--", color="#22c55e", lw=1.5, label=r"$1+2$ ($4.70U_{\mathrm{p}}$)")
        h3, = ax_g.plot(sc200["t_cyc"], sc200["der_13_eV"], "-", color="#facc15", lw=1.55, label=r"$1+3$ ($5.55U_{\mathrm{p}}$)")
        h4, = ax_g.plot(sc200["t_cyc"], sc200["der_11_eV"], ":", color="#e879f9", lw=1.65, label=r"$1+1$ ($6.35U_{\mathrm{p}}$)")
        ax_g.set_xlim(1.5, 6.5)
        ax_g.set_ylim(0.0, 315.0)
        ax_g.xaxis.set_major_locator(mticker.MultipleLocator(1.0))
        ax_g.yaxis.set_major_locator(mticker.MultipleLocator(60.0))
        ax_g.set_xlabel(r"Laser time $t/T_0$", labelpad=3.5)
        ax_g.set_ylabel(r"Photon energy $\hbar\Omega$ (eV)", labelpad=4.0)
        ax_g.tick_params(top=True, right=False)

        cb = fig.colorbar(pcm, cax=cax_g)
        cb.set_label(cb_lbl, fontsize=12.2, labelpad=2.5)
        cb.ax.tick_params(labelsize=11.0)

        leg_g = ax_g.legend(
            handles=[h1, h2, h3, h4],
            loc="lower left", bbox_to_anchor=(0.0, 1.045, 0.363 / 0.340, 0.25), mode="expand",
            ncol=2, fontsize=10.0, handlelength=1.30, handletextpad=0.24,
            columnspacing=0.30, borderpad=0.24, labelspacing=0.18, **LEGEND_STYLE,
        )
        leg_g.get_frame().set_linewidth(0.85)

    add_panel_letters(fig, x1=0.015, x2=0.505, y1=0.984, y2=0.498)
    pdf_p = FIGS / "fig3_cutoffs_and_gabor_3d.pdf"
    png_p = FIGS / "fig3_cutoffs_and_gabor_3d.png"
    fig.savefig(pdf_p)
    fig.savefig(png_p, dpi=220)
    plt.close(fig)
    return pdf_p


# ============================================================================
# FIGURE 4: Dimensionality Comparison (3D vs 1D) & Continuous Dial (Sec. III C)
# ============================================================================
def make_fig4_1d_and_dial() -> Tuple[Path, dict]:
    fig = plt.figure(figsize=(10.0, 8.40))
    ax_a = fig.add_axes([0.095, 0.556, 0.380, 0.278])
    ax_b = fig.add_axes([0.585, 0.556, 0.380, 0.278])
    ax_c = fig.add_axes([0.095, 0.082, 0.380, 0.278])
    ax_d = fig.add_axes([0.585, 0.082, 0.380, 0.278])

    def style_spec(ax, xlim, ylim=(1e-17, 10.0), xstep=60):
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.xaxis.set_major_locator(mticker.MultipleLocator(xstep))
        ax.xaxis.set_minor_locator(mticker.MultipleLocator(xstep / 5))
        ax.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1e0])
        ax.tick_params(top=True, right=True, which="both")
        ax.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)
        ax.set_xlabel(r"Photon energy $\hbar\Omega$ (eV)", labelpad=3.5)
        ax.set_ylabel(r"Normalized yield $S/S_{\max}$", labelpad=4.0)

    # ---- (a) Direct matched-intensity 3D+3D vs 1D+1D spectra (I=1.50 & 2.00) ----
    for I15, E0, p3, p1, col3, col1, lbl3, lbl1 in [
        (1.50, 0.206741, HIGHI_DIR / "he3d_52ch_I150_full.csv", DAY1_DIR / "he1d_400nm_I150.csv",
         C["blue"], C["teal"], r"3D+3D ($I=1.50$)", r"1D+1D ($I=1.50$)"),
        (2.00, 0.238724, I200_DIR / "he3d_52ch_I200_full.csv", DAY1_DIR / "he1d_400nm_I200.csv",
         C["navy"], C["red"], r"3D+3D ($I=2.00$)", r"1D+1D ($I=2.00$)"),
    ]:
        Up = ((E0 ** 2) / (4.0 * OMEGA_400 ** 2)) * EV_PER_AU
        d3 = load_csv(p3); ev3, sp3 = hhg_hann2(d3["t"], d3["acc_z"])
        d1 = load_csv(p1); ev1, sp1 = hhg_hann2(d1["t"], d1["acc"])
        r3 = float(np.max(sp3[(ev3 >= 10.0) & (ev3 <= IP1_EV + 3.17 * Up)]))
        r1 = float(np.max(sp1[(ev1 >= 10.0) & (ev1 <= IP1_EV + 3.17 * Up)]))
        m3 = (ev3 >= 10.0) & (ev3 <= 355.0)
        m1 = (ev1 >= 10.0) & (ev1 <= 355.0)
        ax_a.semilogy(ev3[m3], np.maximum(smooth_lin(ev3, sp3 / r3, 2.0)[m3], 1e-19),
                      "-", color=col3, lw=2.0, label=lbl3)
        ax_a.semilogy(ev1[m1], np.maximum(smooth_lin(ev1, sp1 / r1, 2.0)[m1], 1e-19),
                      "--", color=col1, lw=1.75, label=lbl1)
    Up20 = ((0.238724 ** 2) / (4.0 * OMEGA_400 ** 2)) * EV_PER_AU
    ax_a.axvline(I0_EV + 5.55 * Up20, color=C["orange"], ls=":", lw=1.3, label=r"$I_0+5.55U_{\mathrm{p}}$ ($2.00$)")
    ax_a.axvline(I0_EV + 6.35 * Up20, color=C["purple"], ls="-.", lw=1.25, label=r"$I_0+6.35U_{\mathrm{p}}$ ($2.00$)")
    style_spec(ax_a, (10.0, 355.0), xstep=70)
    leg_a = ax_a.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.25), mode="expand",
        ncol=2, fontsize=9.8, handlelength=1.25, handletextpad=0.22,
        columnspacing=0.28, borderpad=0.24, labelspacing=0.16, **LEGEND_STYLE,
    )
    leg_a.get_frame().set_linewidth(0.85)

    # ---- (b) 1D+1D 3-way control at I=2.25 (Wang et al. 2026 benchmark) ----
    d_f = load_csv(NP_DIR / "np2026_1d_he_full.csv")
    d_v = load_csv(NP_DIR / "np2026_1d_he_vee0.csv")
    d_s = load_csv(NP_DIR / "np2026_1d_he_sae.csv")
    ev_f, sp_f = hhg_hann2(d_f["t"], d_f["acc"])
    ev_v, sp_v = hhg_hann2(d_v["t"], d_v["acc"])
    ev_s, sp_s = hhg_hann2(d_s["t"], d_s["acc"])
    Up225 = ((0.253204 ** 2) / (4.0 * OMEGA_400 ** 2)) * EV_PER_AU
    rf = float(np.max(sp_f[(ev_f >= 10.0) & (ev_f <= 115.0)]))
    rv = float(np.max(sp_v[(ev_v >= 10.0) & (ev_v <= 145.0)]))
    rs = float(np.max(sp_s[(ev_s >= 10.0) & (ev_s <= 115.0)]))
    m2 = (ev_f >= 10.0) & (ev_f <= 340.0)
    ax_b.semilogy(ev_f[m2], np.maximum(smooth_lin(ev_f, sp_f / rf, 1.8)[m2], 1e-19),
                  color=C["navy"], lw=2.0, label=r"1D+1D Full ($V_{ee}=1$)")
    ax_b.semilogy(ev_v[m2], np.maximum(smooth_lin(ev_v, sp_v / rv, 1.8)[m2], 1e-19),
                  "--", color=C["orange"], lw=1.7, label=r"Uncorrelated ($V_{ee}=0$)")
    ax_b.semilogy(ev_s[m2], np.maximum(smooth_lin(ev_s, sp_s / rs, 1.8)[m2], 1e-19),
                  ":", color=C["slate"], lw=1.55, label=r"Matched 1D SAE")
    ax_b.axvline(IP1_EV + 3.17 * Up225, color=C["blue"], ls=":", lw=1.25, label=r"SER ($131\,\mathrm{eV}$)")
    ax_b.axvline(IP2_EV + 3.17 * Up225, color=C["teal"], ls="-.", lw=1.2, label=r"$\mathrm{He}^+$ ($161\,\mathrm{eV}$)")
    ax_b.axvline(I0_EV + 5.55 * Up225, color=C["red"], ls="--", lw=1.25, label=r"DER $1+3$ ($266\,\mathrm{eV}$)")
    style_spec(ax_b, (10.0, 340.0), xstep=60)
    leg_b = ax_b.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.25), mode="expand",
        ncol=2, fontsize=9.8, handlelength=1.25, handletextpad=0.22,
        columnspacing=0.28, borderpad=0.24, labelspacing=0.16, **LEGEND_STYLE,
    )
    leg_b.get_frame().set_linewidth(0.85)

    # ---- (c) Continuous correlation dial lambda_ee = 0 -> 1 spectra at I=2.25 ----
    dial_items = [
        (0.00, NP_DIR / "np2026_1d_he_vee0.csv", C["grey"], ":"),
        (0.25, DAY1_DIR / "he1d_400nm_vee025.csv", C["teal"], "-."),
        (0.50, DAY1_DIR / "he1d_400nm_vee050.csv", C["blue"], "--"),
        (0.75, DAY1_DIR / "he1d_400nm_vee075.csv", C["purple"], "-"),
        (1.00, NP_DIR / "np2026_1d_he_full.csv", C["red"], "-"),
    ]
    dial_yields = []
    for lam, path, col, ls in dial_items:
        d = load_csv(path)
        ev, sp = hhg_hann2(d["t"], d["acc"])
        r_loc = float(np.max(sp[(ev >= 10.0) & (ev <= 145.0)]))
        pn = sp / r_loc
        md = (ev >= 245.0) & (ev <= 280.0)
        dial_yields.append((lam, float(np.mean(pn[md])), float(np.median(pn[md]))))
        mp = (ev >= 120.0) & (ev <= 340.0)
        ax_c.semilogy(ev[mp], np.maximum(smooth_lin(ev, pn, 2.0)[mp], 1e-19),
                      ls=ls, color=col, lw=1.85, label=rf"$\lambda_{{ee}}={lam:.2f}$")
    ax_c.axvspan(245.0, 280.0, color="#e9d5ff", alpha=0.65, zorder=0, lw=0, label="DER band")
    style_spec(ax_c, (120.0, 340.0), ylim=(1e-18, 1e-1), xstep=40)
    ax_c.set_yticks([1e-16, 1e-12, 1e-8, 1e-4])
    leg_c = ax_c.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.25), mode="expand",
        ncol=3, fontsize=9.8, handlelength=1.20, handletextpad=0.20,
        columnspacing=0.26, borderpad=0.24, labelspacing=0.18, **LEGEND_STYLE,
    )
    leg_c.get_frame().set_linewidth(0.85)

    # ---- (d) Integrated DER yield (245-280 eV) vs lambda_ee (NO S_lin!) ----
    lams = np.array([x[0] for x in dial_yields])
    y_mean = np.array([x[1] for x in dial_yields])
    y_med = np.array([x[2] for x in dial_yields])
    ax_d.semilogy(lams, y_mean, "o-", color=C["navy"], lw=2.1, ms=6.8, zorder=5,
                  label="Band mean (245\u2013280 eV)")
    ax_d.semilogy(lams, y_med, "s--", color=C["red"], mfc="white", mew=1.5, lw=1.8, ms=6.0, zorder=4,
                  label="Band median (245\u2013280 eV)")
    ax_d.axhline(y_mean[0], color=C["grey"], ls=":", lw=1.35, label=r"$\lambda_{ee}=0$ floor")
    ax_d.set_xlim(-0.06, 1.06)
    ax_d.set_ylim(1e-18, 2e-11)
    ax_d.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_d.set_yticks([1e-17, 1e-15, 1e-13, 1e-11])
    ax_d.set_xlabel(r"Interaction coupling $\lambda_{ee}$", labelpad=3.5)
    ax_d.set_ylabel(r"Normalized DER band yield", labelpad=4.0)
    ax_d.tick_params(top=True, right=True, which="both")
    ax_d.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)
    leg_d = ax_d.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.25), mode="expand",
        ncol=2, fontsize=10.0, handlelength=1.25, handletextpad=0.22,
        columnspacing=0.28, borderpad=0.24, labelspacing=0.18, **LEGEND_STYLE,
    )
    leg_d.get_frame().set_linewidth(0.85)

    add_panel_letters(fig, x1=0.015, x2=0.505, y1=0.984, y2=0.498)
    pdf_p = FIGS / "fig4_1d_dimensionality_and_dial.pdf"
    png_p = FIGS / "fig4_1d_dimensionality_and_dial.png"
    fig.savefig(pdf_p)
    fig.savefig(png_p, dpi=220)
    plt.close(fig)

    dial_stats = {
        "lambda_ee": lams.tolist(),
        "mean_245_280": y_mean.tolist(),
        "median_245_280": y_med.tolist(),
        "turnon_0_to_025_mean": float(y_mean[1] / y_mean[0]),
        "full_over_vee0_mean": float(y_mean[-1] / y_mean[0]),
    }
    return pdf_p, dial_stats


def main() -> int:
    t0 = time.perf_counter()
    FIGS.mkdir(parents=True, exist_ok=True)
    configure_style()

    # Compute unified cutoffs across ALL 3D+3D and 1D+1D runs first
    all_runs = [
        ("3D_52ch_I090", CLEAN_DIR / "he3d_52ch_I090_full.csv", "acc_z", 0.160000, 3e-15),
        ("3D_88ch_I090", CONV_DIR / "he3d_88ch_I090_full.csv", "acc_z", 0.160000, 3e-15),
        ("3D_dr128_I090", CONV_DIR / "he3d_52ch_I090_dr128.csv", "acc_z", 0.160000, 3e-15),
        ("3D_52ch_I150", HIGHI_DIR / "he3d_52ch_I150_full.csv", "acc_z", 0.206741, 3e-15),
        ("3D_88ch_I150", CONV_DIR / "he3d_88ch_I150_full.csv", "acc_z", 0.206741, 3e-15),
        ("3D_52ch_I200", I200_DIR / "he3d_52ch_I200_full.csv", "acc_z", 0.238724, 3e-15),
        ("1D_I090", DAY1_DIR / "he1d_400nm_I090.csv", "acc", 0.160000, 1e-16),
        ("1D_I150", DAY1_DIR / "he1d_400nm_I150.csv", "acc", 0.206741, 1e-16),
        ("1D_I200", DAY1_DIR / "he1d_400nm_I200.csv", "acc", 0.238724, 1e-16),
        ("1D_I225", NP_DIR / "np2026_1d_he_full.csv", "acc", 0.253204, 1e-16),
        ("1D_I300", DAY1_DIR / "he1d_400nm_I300.csv", "acc", 0.292375, 1e-16),
    ]
    cut_table = {}
    for key, p, col, E0, thr in all_runs:
        d = load_csv(p)
        ev, sp = hhg_hann2(d["t"], d[col])
        cut_table[key] = extract_unified_cutoffs(ev, sp, E0, floor_thr=thr)

    # Also compute I=2.00 3D Full/Vee=0 and Full/SAE ratios in [4.3, 5.6] Up
    d20_f = load_csv(I200_DIR / "he3d_52ch_I200_full.csv")
    d20_v = load_csv(I200_DIR / "he3d_52ch_I200_vee0.csv")
    d20_s = load_csv(I200_DIR / "he3d_sae_I200.csv")
    ev20_f, sp20_f = hhg_hann2(d20_f["t"], d20_f["acc_z"])
    ev20_v, sp20_v = hhg_hann2(d20_v["t"], d20_v["acc_z"])
    s_col = "acc_z" if "acc_z" in d20_s else "a_z"
    ev20_s, sp20_s = hhg_hann2(d20_s["t"], d20_s[s_col])
    Up20 = ((0.238724 ** 2) / (4.0 * OMEGA_400 ** 2)) * EV_PER_AU
    m20 = (ev20_f >= I0_EV + 4.3 * Up20) & (ev20_f <= I0_EV + 5.6 * Up20)

    p1 = make_fig1_methodology_benchmarks()
    p2, f2_stats = make_fig2_3d_dissection_convergence()
    f2_stats["I200_full_over_vee0"] = float(np.mean(sp20_f[m20]) / np.mean(sp20_v[m20]))
    f2_stats["I200_full_over_sae"] = float(np.mean(sp20_f[m20]) / np.mean(sp20_s[m20]))
    p3 = make_fig3_cutoffs_and_gabor(cut_table)
    p4, dial_stats = make_fig4_1d_and_dial()

    sfa_caustics = {}
    for tag_i, E0_i in [("I090", 0.160000), ("I150", 0.206741), ("I200", 0.238724)]:
        Up_i = ((E0_i ** 2) / (4.0 * OMEGA_400 ** 2)) * EV_PER_AU
        sfa_caustics[tag_i] = {
            "Up_eV": Up_i,
            "1+2_eV": exact_2e_sfa_caustic(Up_i, "1+2"),
            "1+3_eV": exact_2e_sfa_caustic(Up_i, "1+3"),
            "1+1_eV": exact_2e_sfa_caustic(Up_i, "1+1"),
        }

    summary = {
        "cutoffs_unified": cut_table,
        "quantum_2e_sfa_caustics_eV": sfa_caustics,
        "dissection_ratios_4p3_to_5p6_Up": f2_stats,
        "dial_1d_I225": dial_stats,
        "gabor_sigma_t_au": 1.0 / (3.0 * OMEGA_400),
        "gabor_sigma_t_cycles": (1.0 / (3.0 * OMEGA_400)) / T0_400,
    }
    out_json = ROOT / "results" / "swarm_audit" / "apl_cp_unified_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    new_json_txt = json.dumps(summary, indent=2) + "\n"
    if not out_json.exists() or out_json.read_text(encoding="utf-8") != new_json_txt:
        out_json.write_text(new_json_txt, encoding="utf-8")
    print(f"Generated all 4 APL CP figures in {time.perf_counter() - t0:.2f} s:")
    for p in (p1, p2, p3, p4):
        print(" ", p)
    print("Saved summary ->", out_json)
    print("\n=== KEY DISSECTION & DIAL STATS ===")
    print("Dissection ratios:", json.dumps(f2_stats, indent=2))
    print("Dial stats:", json.dumps(dial_stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
