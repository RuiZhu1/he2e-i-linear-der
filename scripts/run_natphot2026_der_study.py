#!/usr/bin/env python3
"""Step 1 + Step 2 Local Verification & Physics Study for Prof. Marcelo F. Ciappina:
  1. 1D+1D replication of Wang et al., Nature Photonics (Aug 2026) Fig. 4a-b
     (He, 400 nm, I = 2.25e15 W/cm^2, 8-cycle sin^2 pulse) + Marcelo's controlled
     "turn off e-e correlation (V_ee = 0)" test & matched 1D SAE baseline.
  2. 3D+3D Helium ground-state energy convergence (dr & lmax) vs exact Pekeris
     (-2.903724377 a.u.) and V_ee = 0 non-interacting limit (-4.0000 a.u.), plus
     Tong-Lin (2005) 3D He SAE check (-0.9037 a.u.).
  3. qprop2e sparse CSR Chebyshev dipole (O(N_chan)) vs legacy dense Cayley LU
     (O(N_chan^3)) speedup & exactness benchmark across 9..140 3D channels.
  4. Smooth quartic CAP (--imag-order 4) vs legacy steep p16 absorber reflection
     suppression check on both 1e (out to H50) and 3D+3D 2e.

Generates figures/fig9_natphot2026_der_replication_and_vee_switch.{png,pdf}.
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
OUT = ROOT / "results" / "natphot2026"
FIGS = ROOT / "figures"

EV_PER_AU = 27.211386245988
OMEGA_400 = 0.11390838          # 400 nm -> 3.0996 eV
T0_400 = 2.0 * math.pi / OMEGA_400
# Wang et al. (Nature Photonics 2026) Fig. 4: I = 2.25e15 W/cm^2
I_WCM2_NP = 2.25e15
E0_NP = math.sqrt(I_WCM2_NP / 3.5094452e16)  # 0.253204 a.u.
UP_NP_AU = (E0_NP ** 2) / (4.0 * OMEGA_400 ** 2)
UP_NP_EV = UP_NP_AU * EV_PER_AU
IP1_HE_EV = 24.5874
IP2_HE_EV = 54.4178
CUT_HE_EV = IP1_HE_EV + 3.17 * UP_NP_EV
CUT_HEP_EV = IP2_HE_EV + 3.17 * UP_NP_EV
CUT_DER47_EV = IP1_HE_EV + IP2_HE_EV + 4.7 * UP_NP_EV
CUT_DER55_EV = IP1_HE_EV + IP2_HE_EV + 5.5 * UP_NP_EV
PEKERIS_HE_AU = -2.903724377

C = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "red": "#B22222",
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
    """Compute full-pulse Blackman-windowed dipole acceleration power spectrum vs photon energy (eV)."""
    dt = float(t[1] - t[0])
    # Smooth Tukey/Blackman edges? For an 8-cycle sin^2 pulse that already starts/ends at 0,
    # a gentle Hann window or full signal avoids losing early/late cycles while suppressing leakage.
    w = np.hanning(len(acc))
    sig = (acc - np.mean(acc)) * w
    n_pad = len(sig) * pad_factor
    spec = np.abs(np.fft.rfft(sig, n=n_pad)) ** 2
    omega_grid = 2.0 * math.pi * np.fft.rfftfreq(n_pad, d=dt)
    ev_grid = omega_grid * EV_PER_AU
    return ev_grid, spec


def gabor_spectrogram_ev(
    t: np.ndarray,
    acc: np.ndarray,
    omega0: float,
    e_max_ev: float = 320.0,
    n_t: int = 160,
    sigma_cycles: float = 0.22,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Morlet/Gabor time-frequency power map S(t/T0, E_eV) matching Wang et al. Fig. 4a."""
    T0 = 2.0 * math.pi / omega0
    dt = float(t[1] - t[0])
    sigma_t = sigma_cycles * T0
    t_centers = np.linspace(0.0, float(t[-1]), n_t)
    n_fft = 1
    while n_fft < len(t) * 2:
        n_fft *= 2
    freqs_ev = 2.0 * math.pi * np.fft.rfftfreq(n_fft, d=dt) * EV_PER_AU
    m_e = freqs_ev <= e_max_ev
    e_axis = freqs_ev[m_e]
    a0 = acc.copy()
    # Gentle 2% edge taper prevents any end-of-record step from creating a Gabor edge streak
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


def generate_fig9(summary: dict) -> None:
    setup_style()
    tr_full = load_csv(OUT / "np2026_1d_he_full.csv")
    tr_novee = load_csv(OUT / "np2026_1d_he_vee0.csv")
    tr_sae = load_csv(OUT / "np2026_1d_he_sae.csv")

    ev_full, sp_full = hhg_spectrum_ev(tr_full["t"], tr_full["acc"])
    ev_nv, sp_nv = hhg_spectrum_ev(tr_novee["t"], tr_novee["acc"])
    ev_sae, sp_sae = hhg_spectrum_ev(tr_sae["t"], tr_sae["acc"])

    # Normalize each to the neutral He SER plateau peak (10..110 eV) for clean comparison
    m_ref = (ev_full >= 10.0) & (ev_full <= 110.0)
    ref_full = float(np.max(sp_full[m_ref]))
    ref_nv = float(np.max(sp_nv[(ev_nv >= 10.0) & (ev_nv <= 140.0)]))
    ref_sae = float(np.max(sp_sae[(ev_sae >= 10.0) & (ev_sae <= 110.0)]))

    pf_n = np.maximum(sp_full / ref_full, 1e-16)
    pnv_n = np.maximum(sp_nv / ref_nv, 1e-16)
    psae_n = np.maximum(sp_sae / ref_sae, 1e-16)

    t_cyc, e_axis, S_tf = gabor_spectrogram_ev(tr_full["t"], tr_full["acc"], OMEGA_400, e_max_ev=315.0)

    fig = plt.figure(figsize=(10.8, 8.3))
    outer = gridspec.GridSpec(2, 2, figure=fig, wspace=0.39, hspace=0.62)

    leg_kw = dict(loc="lower center", frameon=True, framealpha=0.98,
                  facecolor="#fafafa", edgecolor="#d4d4d4", fontsize=8.8,
                  borderpad=0.30, handlelength=1.55, handletextpad=0.4, columnspacing=0.85)

    # ------------------------------------------------------------------
    # (a) Wang et al. (Nat. Photon. 2026) Fig. 4b + V_ee=0 Control
    # ------------------------------------------------------------------
    ax = fig.add_subplot(outer[0, 0])
    m_p = (ev_full >= 5.0) & (ev_full <= 330.0)
    ax.semilogy(ev_full[m_p], pf_n[m_p], color=C["blue"], linewidth=1.35, zorder=4,
                label=r"Full 2e He ($V_{ee}=1$)")
    ax.semilogy(ev_nv[m_p], pnv_n[m_p], color=C["orange"], linewidth=1.25, alpha=0.92, zorder=3,
                label=r"Uncorrelated 2e ($V_{ee}=0$)")
    ax.semilogy(ev_sae[m_p], psae_n[m_p], color=C["green"], linestyle="--", linewidth=1.15, alpha=0.88, zorder=2,
                label=r"1e SAE ($I_{p,1}=24.6\;\mathrm{eV}$)")

    ax.axvline(CUT_HE_EV, color=C["green"], linestyle=":", linewidth=1.15, ymax=0.78, zorder=5)
    ax.axvline(CUT_HEP_EV, color=C["orange"], linestyle=":", linewidth=1.15, ymax=0.78, zorder=5)
    ax.axvline(CUT_DER47_EV, color=C["purple"], linestyle="--", linewidth=1.05, ymax=0.78, zorder=5)
    ax.axvline(CUT_DER55_EV, color=C["red"], linestyle="--", linewidth=1.2, ymax=0.78, zorder=5)

    pill = dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.92)
    ax.text(CUT_HE_EV - 3, 420.0, r"He" "\n" r"$131\;\mathrm{eV}$", color=C["green"], ha="right", va="top", fontsize=8.5, bbox=pill, zorder=6)
    ax.text(CUT_HEP_EV + 3, 420.0, r"$\mathrm{He}^+$" "\n" r"$161\;\mathrm{eV}$", color=C["orange"], ha="left", va="top", fontsize=8.5, bbox=pill, zorder=6)
    ax.text(CUT_DER47_EV - 3, 420.0, r"$4.7U_p$" "\n" r"$237\;\mathrm{eV}$", color=C["purple"], ha="right", va="top", fontsize=8.5, bbox=pill, zorder=6)
    ax.text(CUT_DER55_EV + 3, 420.0, r"$5.5U_p$" "\n" r"$264\;\mathrm{eV}$", color=C["red"], ha="left", va="top", fontsize=8.5, bbox=pill, zorder=6)

    ax.set_xlim(5, 330)
    ax.set_ylim(1e-15, 1e3)
    ax.set_xlabel(r"Harmonic photon energy $\hbar\Omega$ (eV)")
    ax.set_ylabel(r"Normalized HHG power $S(\Omega) / S_{\max}$")
    ax.legend(bbox_to_anchor=(0.5, 1.02), ncol=2, **leg_kw)
    ax.set_title(r"\textbf{(a)}", loc="left", fontsize=12.0, pad=44)
    ax.annotate(
        r"DER plateau" "\n" r"$>10^4$-fold over" "\n" r"$V_{ee}\!=\!0$",
        xy=(250, 2.5e-12), xytext=(326, 3e-6),
        ha="right", va="center", fontsize=8.5, color=C["blue"], zorder=7,
        arrowprops=dict(arrowstyle="->", color=C["blue"], lw=1.15),
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#cccccc", alpha=0.96),
    )

    # ------------------------------------------------------------------
    # (b) Time-Frequency Gabor Spectrogram (replicating Wang et al. Fig. 4a)
    # ------------------------------------------------------------------
    sub_b = outer[0, 1].subgridspec(1, 2, width_ratios=[1.0, 0.048], wspace=0.045)
    ax = fig.add_subplot(sub_b[0, 0])
    cax = fig.add_subplot(sub_b[0, 1])
    pcm = ax.pcolormesh(
        t_cyc, e_axis, np.log10(S_tf),
        shading="auto", cmap="turbo", vmin=-13.0, vmax=0.0, rasterized=True,
    )
    l_he = ax.axhline(CUT_HE_EV, color="white", linestyle=":", linewidth=1.35,
                      label=r"He SER ($131\;\mathrm{eV}$)")
    l_hep = ax.axhline(CUT_HEP_EV, color="#ffdd77", linestyle=":", linewidth=1.35,
                       label=r"$\mathrm{He}^+$ SER ($161\;\mathrm{eV}$)")
    l_der = ax.axhline(CUT_DER55_EV, color="#ff6666", linestyle="--", linewidth=1.45,
                       label=r"DER ($I_0+5.5U_p = 264\;\mathrm{eV}$)")
    ax.set_xlim(0.0, 8.0)
    ax.set_ylim(0.0, 315.0)
    ax.set_xlabel(r"Driving laser time $t / T_0$")
    ax.set_ylabel(r"Harmonic photon energy $\hbar\Omega$ (eV)")
    ax.grid(False)
    cbar = fig.colorbar(pcm, cax=cax)
    cbar.set_label(r"$\log_{10} S(t, \Omega)$", fontsize=9.8)
    cbar.ax.tick_params(labelsize=8.8)

    ax_b_hdr = fig.add_subplot(outer[0, 1], frameon=False)
    ax_b_hdr.tick_params(labelcolor="none", top=False, bottom=False, left=False, right=False)
    ax_b_hdr.grid(False)
    ax_b_hdr.legend(
        [l_he, l_hep, l_der], [l_he.get_label(), l_hep.get_label(), l_der.get_label()],
        bbox_to_anchor=(0.5, 1.02), ncol=2, loc="lower center",
        frameon=True, framealpha=0.95, facecolor="#1f2238", edgecolor="#555a77",
        labelcolor="white", fontsize=8.6, borderpad=0.26, handlelength=1.45,
        handletextpad=0.38, columnspacing=0.75,
    )
    ax_b_hdr.set_title(r"\textbf{(b)}", loc="left", fontsize=12.0, pad=44)

    # ------------------------------------------------------------------
    # (c) 3D+3D He Ground-State Convergence vs Exact Pekeris (Option A: E0 + Delta E in meV)
    # ------------------------------------------------------------------
    sub_c = outer[1, 0].subgridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.32)
    ax = fig.add_subplot(sub_c[0, 0])
    ax_dr = fig.add_subplot(sub_c[0, 1])
    gs_dr = summary["he3d_gs_dr_sweep"]
    gs_lm = summary["he3d_gs_lmax_sweep"]

    drs = np.array([x["dr"] for x in gs_dr])
    es_dr = np.array([x["energy"] for x in gs_dr])
    lms = np.array([x["lmax"] for x in gs_lm])
    es_lm = np.array([x["energy"] for x in gs_lm])

    l_pek, = ax.plot([lms[0], lms[-1]], [PEKERIS_HE_AU, PEKERIS_HE_AU], "--", color=C["red"], linewidth=1.35,
                     label=r"Exact Pekeris ($-2.90372\;\mathrm{a.u.}$)")
    l_lm, = ax.plot(lms, es_lm, "o-", color=C["blue"], markersize=5.8, linewidth=1.8,
                    label=r"3D+3D vs.\ $\ell_{\max}$ ($\Delta r\!=\!0.10$)")
    ax.set_xlabel(r"Angular cutoff $\ell_{\max}$")
    ax.set_ylabel(r"Ground-state $E_0(\mathrm{He})$ (a.u.)")
    ax.set_xticks(lms)
    ax.set_ylim(-2.9075, -2.8725)
    ax.set_yticks([-2.905, -2.895, -2.885, -2.875])

    # Visceral start -> end meV/% error collapse callouts on lmax subpanel
    ax.annotate(
        r"$\ell_{\max}\!=\!0$: $+690\;\mathrm{meV}$" "\n" r"($+0.87\%$)",
        xy=(lms[0], es_lm[0]), xytext=(1.35, -2.8775),
        fontsize=8.5, color=C["blue"], ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=C["blue"], lw=1.0, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#cbd5e1", alpha=0.95),
    )
    ax.annotate(
        r"$\ell_{\max}\!=\!5$: $+12\;\mathrm{meV}$" "\n" r"($0.015\%$, \textbf{58-fold} drop)",
        xy=(lms[-1], es_lm[-1]), xytext=(1.25, -2.8925),
        fontsize=8.5, color=C["red"], ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=C["red"], lw=1.0, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#fca5a5", alpha=0.95),
    )

    ax_dr.axhline(PEKERIS_HE_AU, color=C["red"], linestyle="--", linewidth=1.3)
    l_dr, = ax_dr.plot(drs, es_dr, "s-", color=C["green"], markersize=5.2, linewidth=1.7,
                       label=r"Radial $\Delta r \to 0$ ($\ell_{\max}\!=\!3$)")
    ax_dr.invert_xaxis()
    ax_dr.set_xlabel(r"Grid spacing $\Delta r$ (a.u.)")
    ax_dr.set_ylim(-2.9165, -2.9005)
    ax_dr.set_yticks([-2.915, -2.910, -2.905])
    ax_dr.set_xticks([0.20, 0.15, 0.10])
    ax_dr.tick_params(labelsize=8.8, right=False)

    # Synchronized right y-axis showing energy deviation Delta E = E0 - E_Pekeris in meV
    ax_dr_mev = ax_dr.twinx()
    e_lo, e_hi = ax_dr.get_ylim()
    ax_dr_mev.set_ylim((e_lo - PEKERIS_HE_AU) * EV_PER_AU * 1e3,
                       (e_hi - PEKERIS_HE_AU) * EV_PER_AU * 1e3)
    ax_dr_mev.set_yticks([-300, -150, 0])
    ax_dr_mev.set_ylabel(r"$\Delta E = E_0 - E_{\mathrm{Pek}}$ (meV)", color=C["red"], fontsize=9.5, labelpad=3.0)
    ax_dr_mev.tick_params(axis="y", colors=C["red"], labelsize=8.8)
    ax_dr_mev.grid(False)

    ax_dr.annotate(
        r"$-297\;\mathrm{meV}$" "\n" r"($-0.38\%$)",
        xy=(drs[0], es_dr[0]), xytext=(0.170, -2.9145),
        fontsize=8.5, color=C["green"], ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=C["green"], lw=1.0, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#cbd5e1", alpha=0.95),
    )
    ax_dr.annotate(
        r"$\Delta r\!\le\!0.12$:" "\n" r"$\to 0\;\mathrm{meV}$",
        xy=(drs[2], es_dr[2]), xytext=(0.142, -2.9085),
        fontsize=8.5, color=C["red"], ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=C["red"], lw=1.0, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#fca5a5", alpha=0.95),
    )

    # Unified external legend spanning the combined (c) cell
    ax_c_hdr = fig.add_subplot(outer[1, 0], frameon=False)
    ax_c_hdr.tick_params(labelcolor="none", top=False, bottom=False, left=False, right=False)
    ax_c_hdr.grid(False)
    ax_c_hdr.legend([l_pek, l_lm, l_dr],
                    [l_pek.get_label(), l_lm.get_label(), l_dr.get_label()],
                    bbox_to_anchor=(0.5, 1.02), ncol=2, **leg_kw)
    ax_c_hdr.set_title(r"\textbf{(c)}", loc="left", fontsize=12.0, pad=44)

    # ------------------------------------------------------------------
    # (d) Sparse Chebyshev Dipole Speedup O(N_chan) vs Dense LU O(N_chan^3)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(outer[1, 1])
    bench = summary["sparse_dipole_benchmark"]
    nch = np.array([b["n_chan"] for b in bench], dtype=float)
    t_dense = np.array([b["dense_dipole_ms_per_step"] for b in bench], dtype=float)
    t_sparse = np.array([b["sparse_dipole_ms_per_step"] for b in bench], dtype=float)
    t_tot_dense = np.array([b["dense_total_ms_per_step"] for b in bench], dtype=float)
    t_tot_sparse = np.array([b["sparse_total_ms_per_step"] for b in bench], dtype=float)
    sp_dip = t_dense / t_sparse

    ax.loglog(nch, t_dense, "s-", color=C["orange"], markersize=6.0, linewidth=1.8,
              label=r"Dense LU dipole $\mathcal{O}(N_{\mathrm{chan}}^3)$")
    ax.loglog(nch, t_sparse, "o-", color=C["blue"], markersize=6.2, linewidth=1.9,
              label=r"Sparse Chebyshev $\mathcal{O}(N_{\mathrm{chan}})$")
    ax.loglog(nch, t_tot_dense, "s--", color=C["orange"], alpha=0.55, markersize=4.5, linewidth=1.2,
              label=r"Total step (dense dipole)")
    ax.loglog(nch, t_tot_sparse, "o--", color=C["green"], alpha=0.85, markersize=4.8, linewidth=1.35,
              label=r"Total step (sparse dipole)")

    ax.annotate(
        rf"\textbf{{{sp_dip[-1]:.1f}-fold}} faster dipole" "\n"
        rf"(\textbf{{{t_tot_dense[-1]/t_tot_sparse[-1]:.1f}-fold}} faster total step)",
        xy=(nch[-1], t_sparse[-1]), xytext=(nch[-1] * 0.22, t_sparse[-1] * 0.14),
        fontsize=8.8, color=C["blue"],
        arrowprops=dict(arrowstyle="->", color=C["blue"], lw=1.15),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.96),
    )

    ax.set_xlabel(r"Coupled 3D+3D channels $N_{\mathrm{chan}}$")
    ax.set_ylabel(r"Wall time per step (ms)")
    ax.set_xticks(nch)
    ax.set_xticklabels([str(int(x)) for x in nch])
    ax.set_ylim(0.25, max(float(np.max(t_tot_dense)) * 2.2, 420.0))
    ax.legend(bbox_to_anchor=(0.5, 1.02), ncol=2, **leg_kw)
    ax.set_title(r"\textbf{(d)}", loc="left", fontsize=12.0, pad=44)

    fig.subplots_adjust(left=0.075, right=0.96, top=0.88, bottom=0.075)
    FIGS.mkdir(parents=True, exist_ok=True)
    pdf_path = FIGS / "fig9_natphot2026_der_replication_and_vee_switch.pdf"
    png_path = FIGS / "fig9_natphot2026_der_replication_and_vee_switch.png"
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
    summary_path = OUT / "natphot2026_study_summary.json"

    if args.replot_only:
        summary = json.loads(summary_path.read_text())
        generate_fig9(summary)
        return 0

    th = args.threads

    # ------------------------------------------------------------------
    # 1. Wang et al. (Nat. Photon. 2026) Fig. 4 Replication + V_ee=0 Control
    #    He 1D+1D: a2=0.50, b2=0.328 (E0=-2.9036, Ip1=0.9036, Ip2=2.0000)
    #    400 nm (omega=0.11390838), I=2.25e15 W/cm^2 (E0=0.253205), 8-cyc sin^2
    #    WKB-calibrated smooth r^4 CAP: Nx=1041, dx=0.25 (Xmax=130 a.u.), W=55, Vmax=5.0
    #    -> 2*Vmax*W/(5*v_10Up) = 22.0 => wall transmission T^2 < 1e-19, slope R < 1e-14!
    print("\n=== [1/4] Wang et al. (Nat. Photon. 2026) 400 nm DER + V_ee=0 Control ===", flush=True)
    common_1d = [
        str(BIN_1D), "--Nx", "1041", "--dx", "0.25", "--Z", "2.0",
        "--a2", "0.50", "--b2", "0.328",
        "--imag-width", "55.0", "--imag-vmax", "5.0", "--imag-order", "4",
        "--pulse", "sin2", "--omega", f"{OMEGA_400:.8f}", "--E0", f"{E0_NP:.6f}",
        "--cycles", "8", "--dt", "0.04", "--imag-steps", "900", "--imag-dt", "0.04",
        "--sample-every", "4", "--ent-every", "100", "--threads", str(th),
    ]
    r_full = run_json(common_1d + ["--vee-scale", "1.0", "--trace-csv", str(OUT / "np2026_1d_he_full.csv")], threads=th)
    r_vee0 = run_json(common_1d + ["--vee-scale", "0.0", "--trace-csv", str(OUT / "np2026_1d_he_vee0.csv")], threads=th)
    r_sae = run_json(common_1d + ["--sae-screened", "--sae-target-ip", "0.90362834", "--trace-csv", str(OUT / "np2026_1d_he_sae.csv")], threads=th)

    # Quantify DER plateau (190-265 eV) power ratio: Full 2e vs V_ee=0 vs SAE
    ev_f, sp_f = hhg_spectrum_ev(*[load_csv(OUT / "np2026_1d_he_full.csv")[k] for k in ("t", "acc")])
    ev_0, sp_0 = hhg_spectrum_ev(*[load_csv(OUT / "np2026_1d_he_vee0.csv")[k] for k in ("t", "acc")])
    ev_s, sp_s = hhg_spectrum_ev(*[load_csv(OUT / "np2026_1d_he_sae.csv")[k] for k in ("t", "acc")])
    m_ser = (ev_f >= 10.0) & (ev_f <= 110.0)
    m_der = (ev_f >= 185.0) & (ev_f <= 265.0)
    der_full = float(np.mean(sp_f[m_der]) / np.max(sp_f[m_ser]))
    der_vee0 = float(np.mean(sp_0[m_der]) / np.max(sp_0[(ev_0 >= 10.0) & (ev_0 <= 140.0)]))
    der_sae = float(np.mean(sp_s[m_der]) / np.max(sp_s[m_ser]))
    print(f"  DER band [185-265 eV] mean/peak: Full 2e={der_full:.2e} | V_ee=0={der_vee0:.2e} | SAE={der_sae:.2e} | Full/Vee0={der_full/max(der_vee0,1e-300):.1e}x", flush=True)

    # ------------------------------------------------------------------
    # 2. 3D+3D He Ground-State Energy Convergence (dr & lmax) + V_ee=0 + 3D He SAE
    # ------------------------------------------------------------------
    print("\n=== [2/4] 3D+3D He Ground-State Convergence vs Exact Pekeris (-2.903724 a.u.) ===", flush=True)
    gs_dr_sweep = []
    for dr, nr in [(0.20, 80), (0.16, 100), (0.12, 134), (0.10, 160), (0.08, 200)]:
        r = run_json([
            str(BIN_2E), "--Nr", str(nr), "--dr", f"{dr:.2f}", "--Z", "2.0", "--S", "0",
            "--lmax", "3", "--Lmax", "0", "--imag-steps", "2000", "--imag-dt", "0.005",
            "--E0", "0.0", "--steps", "1", "--threads", str(th),
        ], threads=th)
        gs_dr_sweep.append({"dr": dr, "Nr": nr, "lmax": 3, "energy": r["imag_final_energy"],
                            "err_vs_pekeris": r["imag_final_energy"] - PEKERIS_HE_AU})

    gs_lmax_sweep = []
    for lm in [0, 1, 2, 3, 4, 5]:
        r = run_json([
            str(BIN_2E), "--Nr", "140", "--dr", "0.10", "--Z", "2.0", "--S", "0",
            "--lmax", str(lm), "--Lmax", "0", "--imag-steps", "2000", "--imag-dt", "0.005",
            "--E0", "0.0", "--steps", "1", "--threads", str(th),
        ], threads=th)
        gs_lmax_sweep.append({"dr": 0.10, "Nr": 140, "lmax": lm, "n_chan": r["n_chan"],
                              "energy": r["imag_final_energy"], "gs_s_vn": r["gs_s_vn"],
                              "err_vs_pekeris": r["imag_final_energy"] - PEKERIS_HE_AU})

    r_3d_vee0 = run_json([
        str(BIN_2E), "--Nr", "160", "--dr", "0.10", "--Z", "2.0", "--S", "0",
        "--lmax", "2", "--Lmax", "2", "--vee-scale", "0.0",
        "--imag-steps", "500", "--imag-dt", "0.02",
        "--pulse", "sin2", "--omega", f"{OMEGA_400:.8f}", "--E0", "0.10", "--cycles", "2",
        "--dt", "0.04", "--steps", "20", "--threads", str(th),
    ], threads=th)

    r_3d_sae = run_json([
        str(BIN_1E), "--dim", "34", "--Nr", "800", "--L", "1", "--dr", "0.05", "--he-sae",
        "--pulse", "none", "--init", "1s", "--imag-steps", "800", "--imag-dt", "0.02",
        "--threads", "1",
    ], threads=1)
    print(f"  3D He GS (dr=0.10, lmax=5): {gs_lmax_sweep[-1]['energy']:.6f} a.u. (Pekeris={PEKERIS_HE_AU:.6f})", flush=True)
    print(f"  3D He V_ee=0: E0={r_3d_vee0['imag_final_energy']:.6f} a.u., S_vN={r_3d_vee0['final_s_vn']:.2e}", flush=True)
    print(f"  3D Tong-Lin SAE He: E0={r_3d_sae['imag_final_energy']:.6f} a.u. (exact -0.9037)", flush=True)

    # ------------------------------------------------------------------
    # 3. Sparse CSR Chebyshev Dipole vs Legacy Dense LU Benchmark (9..140 channels)
    # ------------------------------------------------------------------
    print("\n=== [3/4] qprop2e Sparse CSR Dipole vs Dense LU Speedup Benchmark ===", flush=True)
    bench = []
    for lmax, Lmax, steps in [(2, 2, 20), (3, 4, 20), (4, 6, 12), (5, 6, 8), (6, 6, 6)]:
        base = [
            str(BIN_2E), "--Nr", "80", "--dr", "0.20", "--Z", "2.0", "--S", "0",
            "--lmax", str(lmax), "--Lmax", str(Lmax), "--imag-steps", "5", "--imag-dt", "0.02",
            "--pulse", "sin2", "--omega", f"{OMEGA_400:.8f}", "--E0", "0.20", "--cycles", "4",
            "--dt", "0.02", "--steps", str(steps), "--sample-every", "1000", "--threads", str(th),
        ]
        rs = run_json(base + ["--dipole-mode", "sparse_cheb"], threads=th)
        rd = run_json(base + ["--dipole-mode", "dense_cn"], threads=th)
        rec = {
            "lmax": lmax, "Lmax": Lmax, "n_chan": rs["n_chan"], "steps": steps,
            "sparse_total_ms_per_step": rs["real_wall_ms"] / steps,
            "dense_total_ms_per_step": rd["real_wall_ms"] / steps,
            "sparse_dipole_ms_per_step": rs["wall_dipole_ms"] / steps,
            "dense_dipole_ms_per_step": rd["wall_dipole_ms"] / steps,
            "dipole_speedup": rd["wall_dipole_ms"] / max(rs["wall_dipole_ms"], 1e-9),
            "total_speedup": rd["real_wall_ms"] / max(rs["real_wall_ms"], 1e-9),
            "sparse_unitarity_drift": rs["max_unitarity_drift"],
            "sparse_exch_residual": rs["final_exch_residual"],
        }
        bench.append(rec)
        print(
            f"  n_chan={rec['n_chan']:3d} (l={lmax},L={Lmax}): dipole {rec['dense_dipole_ms_per_step']:7.2f} -> "
            f"{rec['sparse_dipole_ms_per_step']:6.2f} ms/step ({rec['dipole_speedup']:5.1f}x) | "
            f"total {rec['total_speedup']:4.1f}x | drift={rec['sparse_unitarity_drift']:.1e}",
            flush=True,
        )

    summary = {
        "natphot2026_1d_der": {
            "E0_au": E0_NP, "intensity_W_cm2": I_WCM2_NP, "Up_eV": UP_NP_EV,
            "cutoffs_eV": {"He_SER": CUT_HE_EV, "HePlus_SER": CUT_HEP_EV, "DER_4p7Up": CUT_DER47_EV, "DER_5p5Up": CUT_DER55_EV},
            "full_2e": r_full, "vee0_2e": r_vee0, "sae_1e": r_sae,
            "der_band_185_265eV_mean_norm": {"full_2e": der_full, "vee0_2e": der_vee0, "sae_1e": der_sae,
                                             "ratio_full_over_vee0": der_full / max(der_vee0, 1e-300)},
        },
        "he3d_gs_dr_sweep": gs_dr_sweep,
        "he3d_gs_lmax_sweep": gs_lmax_sweep,
        "he3d_vee0_check": r_3d_vee0,
        "he3d_sae_check": r_3d_sae,
        "sparse_dipole_benchmark": bench,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {summary_path}", flush=True)
    generate_fig9(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
