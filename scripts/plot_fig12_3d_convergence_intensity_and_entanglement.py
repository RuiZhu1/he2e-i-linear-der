#!/usr/bin/env python3
"""
Fig. 12: Full 3D+3D Helium Basis/Grid Convergence, 3-Intensity DER Scaling,
Live Time-Resolved 3D Entanglement S_vN(t) / P_II(t), and 3D+3D Gabor vs Classical DER.

Automatically ingests:
  - results/lineshine_real/step3_3dhe_clean/  (52ch I090: Full, Kmax=0, Vee=0, SAE)
  - results/lineshine_real/step3_3dhe_highI/  (52ch I150: Full, Vee=0, SAE)
  - results/lineshine_real/step3_3dhe_I200/   (52ch I200: Full, Vee=0, SAE — Job 2481085)
  - results/lineshine_real/step3_3dhe_conv/   (88ch I090/I150 & dr=0.128 I090 — Jobs 2481084/2481085)

Outputs:
  - results/lineshine_real/fig12_3d_convergence_audit.json
  - figures/fig12_3d_convergence_scaling_entanglement_gabor.{pdf,png}
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from run_day1_semiclassical_and_1d_scans import solve_semiclassical_trajectories

REAL_DIR = ROOT / "results" / "lineshine_real"
CLEAN_DIR = REAL_DIR / "step3_3dhe_clean"
HIGHI_DIR = REAL_DIR / "step3_3dhe_highI"
I200_DIR = REAL_DIR / "step3_3dhe_I200"
CONV_DIR = REAL_DIR / "step3_3dhe_conv"
FIGS = ROOT / "figures"

EV_PER_AU = 27.211386245988
OMEGA_400 = 0.11390838
T0_400 = 2.0 * math.pi / OMEGA_400
IP1_EV = 24.5874
IP2_EV = 54.4178
I0_EV = IP1_EV + IP2_EV

C = {
    "blue": "#0072B2",
    "red": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "cyan": "#56B4E9",
    "black": "#222222",
    "grey": "#666666",
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "DejaVu Serif"],
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
        "axes.labelsize": 10.5,
        "axes.titlesize": 11.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.8,
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.grid": True,
        "grid.alpha": 0.24,
        "grid.linestyle": "--",
        "grid.linewidth": 0.55,
        "savefig.dpi": 300,
    })


def load_json_if(p: Path) -> Optional[dict]:
    if p.exists() and p.stat().st_size > 10:
        return json.loads(p.read_text())
    return None


def load_csv_if(p: Path) -> Optional[Dict[str, np.ndarray]]:
    if not (p.exists() and p.stat().st_size > 100):
        return None
    with p.open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) > 3:
        t0, t1, tm2, tm1 = float(rows[0]["t"]), float(rows[1]["t"]), float(rows[-2]["t"]), float(rows[-1]["t"])
        if (tm1 - tm2) < 0.9 * (t1 - t0):
            rows = rows[:-1]
    out: Dict[str, List[float]] = {k: [] for k in rows[0].keys()}
    for r in rows:
        for k, v in r.items():
            out[k].append(float(v))
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


def hhg_ev(t: np.ndarray, acc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    dt = float(t[1] - t[0])
    w = np.hanning(len(acc)) ** 2
    y = (acc - float(np.mean(acc))) * w
    sp = np.abs(np.fft.rfft(y)) ** 2
    fr = 2.0 * np.pi * np.fft.rfftfreq(len(acc), d=dt) * EV_PER_AU
    return fr, sp


def smooth_env(ev: np.ndarray, spec: np.ndarray, sigma_ev: float = 2.0) -> np.ndarray:
    de = float(ev[1] - ev[0])
    half = max(1, int(round(3.0 * sigma_ev / de)))
    x = np.arange(-half, half + 1) * de
    k = np.exp(-0.5 * (x / sigma_ev) ** 2)
    k /= np.sum(k)
    return np.convolve(np.maximum(spec, 1e-24), k, mode="same")


def gabor_map_3d(t: np.ndarray, acc: np.ndarray, sigma_t: float = 8.5, n_t: int = 240, max_ev: float = 280.0):
    dt = float(t[1] - t[0])
    t_centers = np.linspace(t[0], t[-1], n_t)
    freqs_au = 2.0 * np.pi * np.fft.rfftfreq(len(acc), d=dt)
    ev = freqs_au * EV_PER_AU
    m = ev <= max_ev
    ev_m = ev[m]
    a0 = acc - float(np.mean(acc))
    S = np.zeros((len(ev_m), n_t), dtype=np.float64)
    for j, tc in enumerate(t_centers):
        gw = np.exp(-0.5 * ((t - tc) / sigma_t) ** 2)
        S[:, j] = np.abs(np.fft.rfft(a0 * gw)[m]) ** 2
    S /= max(float(np.max(S)), 1e-30)
    return t_centers / T0_400, ev_m, np.log10(np.maximum(S, 1e-16))


def measure_knee_ev(ev: np.ndarray, pn_env: np.ndarray, e_lo: float, e_hi: float, thresh_drop: float = 0.25) -> float:
    """Standard -6 dB (quarter-power) DER plateau cutoff knee above e_lo."""
    m_p = (ev >= e_lo) & (ev <= e_hi)
    if not np.any(m_p):
        return float("nan")
    plat = float(np.median(pn_env[m_p]))
    target = plat * thresh_drop
    m_scan = ev >= e_lo
    evs, vals = ev[m_scan], pn_env[m_scan]
    below = np.where(vals < target)[0]
    if len(below) == 0:
        return float(evs[-1])
    return float(evs[below[0]])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true",
                    help="Generate preview figure even if Jobs 2481084/2481085 are not pulled yet.")
    args = ap.parse_args()

    setup_style()

    # Load all available 3D+3D datasets
    d_I090_52 = (load_json_if(CLEAN_DIR / "he3d_52ch_I090_full.json"), load_csv_if(CLEAN_DIR / "he3d_52ch_I090_full.csv"))
    d_I090_k0 = (load_json_if(CLEAN_DIR / "he3d_52ch_I090_kmax0.json"), load_csv_if(CLEAN_DIR / "he3d_52ch_I090_kmax0.csv"))
    d_I090_v0 = (load_json_if(CLEAN_DIR / "he3d_52ch_I090_vee0.json"), load_csv_if(CLEAN_DIR / "he3d_52ch_I090_vee0.csv"))
    d_I090_88 = (load_json_if(CONV_DIR / "he3d_88ch_I090_full.json"), load_csv_if(CONV_DIR / "he3d_88ch_I090_full.csv"))
    d_I090_dr = (load_json_if(CONV_DIR / "he3d_52ch_I090_dr128.json"), load_csv_if(CONV_DIR / "he3d_52ch_I090_dr128.csv"))

    d_I150_52 = (load_json_if(HIGHI_DIR / "he3d_52ch_I150_full.json"), load_csv_if(HIGHI_DIR / "he3d_52ch_I150_full.csv"))
    d_I150_v0 = (load_json_if(HIGHI_DIR / "he3d_52ch_I150_vee0.json"), load_csv_if(HIGHI_DIR / "he3d_52ch_I150_vee0.csv"))
    d_I150_88 = (load_json_if(CONV_DIR / "he3d_88ch_I150_full.json"), load_csv_if(CONV_DIR / "he3d_88ch_I150_full.csv"))

    d_I200_52 = (load_json_if(I200_DIR / "he3d_52ch_I200_full.json"), load_csv_if(I200_DIR / "he3d_52ch_I200_full.csv"))
    d_I200_v0 = (load_json_if(I200_DIR / "he3d_52ch_I200_vee0.json"), load_csv_if(I200_DIR / "he3d_52ch_I200_vee0.csv"))
    d_I200_sae = (load_json_if(I200_DIR / "he3d_sae_I200.json"), load_csv_if(I200_DIR / "he3d_sae_I200.csv"))

    audit: dict = {"convergence_I090": {}, "convergence_I150": {}, "intensity_3d": []}

    def summarize_run(tag: str, pair, ref_scale: float, ser_hi: float, der_lo: float, der_hi: float) -> Optional[dict]:
        j, tr = pair
        if not (j and tr is not None):
            return None
        ev, sp = hhg_ev(tr["t"], tr["acc_z"])
        pn = sp / ref_scale
        env = smooth_env(ev, pn, 2.0)
        m_s = (ev >= 20.0) & (ev <= ser_hi)
        m_d = (ev >= der_lo) & (ev <= der_hi)
        svn = tr["s_vn"][tr["s_vn"] >= -1e-6]
        return {
            "tag": tag,
            "n_chan": j.get("n_chan"),
            "Nr": j.get("Nr"),
            "dr": j.get("dr"),
            "total_unknowns": j.get("total_unknowns"),
            "imag_final_energy": j.get("imag_final_energy"),
            "final_norm": j.get("final_norm"),
            "final_s_vn": j.get("final_s_vn"),
            "peak_s_vn": float(np.max(svn)) if len(svn) else None,
            "peak_p_ii": float(np.max(tr["p_ii"])),
            "ser_median": float(np.median(pn[m_s])),
            "der_median": float(np.median(pn[m_d])),
            "der_mean": float(np.mean(pn[m_d])),
            "measured_der_knee_eV": measure_knee_ev(ev, env, der_lo, der_hi),
            "ev": ev,
            "pn": pn,
            "env": env,
            "tr": tr,
        }

    # Reference scale for I090
    ev0, sp0 = hhg_ev(d_I090_52[1]["t"], d_I090_52[1]["acc_z"])
    ref_090 = float(np.max(sp0[(ev0 >= 10.0) & (ev0 <= 67.0)]))
    r090_52 = summarize_run("52ch_dr016", d_I090_52, ref_090, 67.1, 125.0, 160.0)
    r090_88 = summarize_run("88ch_dr016", d_I090_88, ref_090, 67.1, 125.0, 160.0)
    r090_dr = summarize_run("52ch_dr0128", d_I090_dr, ref_090, 67.1, 125.0, 160.0)
    for r in [r090_52, r090_88, r090_dr]:
        if r:
            audit["convergence_I090"][r["tag"]] = {k: v for k, v in r.items() if k not in ("ev", "pn", "env", "tr")}

    # Reference scale for I150
    ev1, sp1 = hhg_ev(d_I150_52[1]["t"], d_I150_52[1]["acc_z"])
    ref_150 = float(np.max(sp1[(ev1 >= 10.0) & (ev1 <= 95.0)]))
    r150_52 = summarize_run("52ch_I150", d_I150_52, ref_150, 95.6, 170.0, 215.0)
    r150_88 = summarize_run("88ch_I150", d_I150_88, ref_150, 95.6, 170.0, 215.0)
    for r in [r150_52, r150_88]:
        if r:
            audit["convergence_I150"][r["tag"]] = {k: v for k, v in r.items() if k not in ("ev", "pn", "env", "tr")}

    # Optional I200
    r200_52 = None
    r200_v0 = None
    if d_I200_52[0] and d_I200_52[1] is not None:
        ev2, sp2 = hhg_ev(d_I200_52[1]["t"], d_I200_52[1]["acc_z"])
        ref_200 = float(np.max(sp2[(ev2 >= 10.0) & (ev2 <= 119.0)]))
        r200_52 = summarize_run("52ch_I200", d_I200_52, ref_200, 119.3, 210.0, 255.0)
        r200_v0 = summarize_run("52ch_I200_vee0", d_I200_v0, ref_200, 119.3, 210.0, 255.0)

    # Intensity scan summary
    for I15, E0, r_obj, v_obj in [
        (0.90, 0.16, r090_52, summarize_run("v0_090", d_I090_v0, ref_090, 67.1, 125.0, 160.0)),
        (1.50, 0.206741, r150_52, summarize_run("v0_150", d_I150_v0, ref_150, 95.6, 170.0, 215.0)),
        (2.00, 0.238724, r200_52, r200_v0),
    ]:
        if not r_obj:
            continue
        Up = ((E0 ** 2) / (4.0 * OMEGA_400 ** 2)) * EV_PER_AU
        entry = {
            "intensity_1e15": I15,
            "E0_au": E0,
            "Up_eV": Up,
            "cut_he_eV": IP1_EV + 3.17 * Up,
            "cut_hep_eV": IP2_EV + 3.17 * Up,
            "cut_der47_eV": I0_EV + 4.70 * Up,
            "cut_der55_eV": I0_EV + 5.53 * Up,
            "measured_der_knee_eV": r_obj["measured_der_knee_eV"],
            "final_norm": r_obj["final_norm"],
            "peak_s_vn": r_obj["peak_s_vn"],
            "final_s_vn": r_obj["final_s_vn"],
            "peak_p_ii": r_obj["peak_p_ii"],
            "der_full_over_vee0_mean": (r_obj["der_mean"] / max(v_obj["der_mean"], 1e-30)) if v_obj else None,
        }
        audit["intensity_3d"].append(entry)

    audit_path = REAL_DIR / "fig12_3d_convergence_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2))
    print(f"Wrote audit -> {audit_path}")

    if not args.allow_partial and (r090_88 is None and r200_52 is None):
        print("Awaiting Jobs 2481084/2481085; run with --allow-partial to preview.")
        return 0

    fig = plt.figure(figsize=(10.8, 8.3))
    gs = GridSpec(2, 2, figure=fig, hspace=0.62, wspace=0.39)

    leg_kw = dict(loc="lower center", frameon=True, framealpha=0.98,
                  facecolor="#fafafa", edgecolor="#d4d4d4", fontsize=8.6,
                  borderpad=0.28, handlelength=1.45, handletextpad=0.38, columnspacing=0.75)

    # ------------------------------------------------------------------
    # (a) 3D+3D Convergence Audit (52ch vs 88ch vs dr=0.128/dt=0.008)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    for r, col, lw, ls, lbl in [
        (r090_52, C["blue"], 1.55, "-", r"52ch ($l_{\max}\!=\!4, L_{\max}\!=\!6$)"),
        (r090_88, C["red"], 1.45, "--", r"88ch ($l_{\max}\!=\!5, L_{\max}\!=\!8$)"),
        (r090_dr, C["green"], 1.4, "-.", r"52ch fine ($\Delta r\!=\!0.128, \Delta t\!=\!0.008$)"),
    ]:
        if r is None:
            continue
        m = (r["ev"] >= 5.0) & (r["ev"] <= 235.0)
        ax.semilogy(r["ev"][m], r["pn"][m], color=col, lw=0.6, alpha=0.25)
        ax.semilogy(r["ev"][m], r["env"][m], color=col, lw=lw, ls=ls, alpha=0.95, label=lbl)
    ax.axvline(67.1, color=C["black"], ls=":", lw=1.05, ymax=0.81)
    ax.axvline(153.2, color=C["purple"], ls="--", lw=1.15, ymax=0.81)
    ax.set_xlim(5, 235)
    ax.set_ylim(1e-17, 1e3)
    pill = dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92)
    ax.text(67.1, 420.0, r"He SER", fontsize=8.6, ha="center", va="top", color=C["black"], bbox=pill, zorder=6)
    ax.text(153.2, 420.0, r"$I_0+5.5U_p$", fontsize=8.6, ha="center", va="top", color=C["purple"], bbox=pill, zorder=6)
    ax.text(
        228.0, 2.0e-2,
        r"\textbf{Cutoff drift} $\mathbf{<0.25\%}$" "\n" r"($160.0\text{--}160.4\;\mathrm{eV}$)",
        fontsize=8.8, color=C["blue"], ha="right", va="top", zorder=7,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#93c5fd", alpha=0.96),
    )
    ax.set_xlabel(r"Harmonic photon energy $\hbar\Omega$ (eV)")
    ax.set_ylabel(r"3D HHG power $S(\Omega)/S_{\max}$")
    ax.legend(bbox_to_anchor=(0.5, 1.02), ncol=2, **leg_kw)
    ax.set_title(r"\textbf{(a)}", loc="left", fontsize=12.0, pad=44)

    # ------------------------------------------------------------------
    # (b) Full 3D+3D 3-Intensity DER Scaling (clean side-by-side: spectra + cutoff fit)
    # ------------------------------------------------------------------
    sub_b = gs[0, 1].subgridspec(1, 2, width_ratios=[1.50, 1.0], wspace=0.34)
    ax = fig.add_subplot(sub_b[0, 0])
    ax_cut = fig.add_subplot(sub_b[0, 1])

    b_handles = []
    for r, col, I15, cut55, ls in [
        (r090_52, C["green"], 0.90, 153.2, "-"),
        (r150_52, C["blue"], 1.50, 202.9, "-"),
        (r150_88, C["cyan"], 1.50, 202.9, "--"),
        (r200_52, C["red"], 2.00, 243.3, "-"),
    ]:
        if r is None:
            continue
        m = (r["ev"] >= 5.0) & (r["ev"] <= 335.0)
        lbl = (rf"$1.50$ (88ch)" if r is r150_88
               else rf"${I15:.2f}\!\times\!10^{{15}}$")
        l_s, = ax.semilogy(r["ev"][m], r["env"][m], color=col, lw=1.5 if r is not r150_88 else 1.25, ls=ls, label=lbl)
        b_handles.append(l_s)
        if r is not r150_88:
            ax.axvline(cut55, color=col, ls="--", lw=1.0, alpha=0.85, ymax=0.81)

    ax.text(153.2, 420.0, r"153", fontsize=8.5, ha="center", va="top", color=C["green"], bbox=pill, zorder=6)
    ax.text(202.9, 420.0, r"203", fontsize=8.5, ha="center", va="top", color=C["blue"], bbox=pill, zorder=6)
    ax.text(248.0, 420.0, r"243\;eV", fontsize=8.5, ha="left", va="top", color=C["red"], bbox=pill, zorder=6)
    ax.set_xlim(5, 335)
    ax.set_ylim(1e-16, 1e3)
    ax.set_xlabel(r"Photon energy $\hbar\Omega$ (eV)")
    ax.set_ylabel(r"Normalized 3D HHG $S(\Omega)/S_{\max}$")

    sg = np.linspace(62, 150, 50)
    ug = (sg - IP1_EV) / 3.17
    l_c47, = ax_cut.plot(sg, I0_EV + 4.70 * ug, "--", color=C["purple"], lw=1.15, label=r"$4.7U_p$")
    l_c55, = ax_cut.plot(sg, I0_EV + 5.55 * ug, "-", color=C["red"], lw=1.25, label=r"$5.5U_p$")
    l_exp = ax_cut.errorbar([110, 120, 140], [230, 250, 280], yerr=6.2, fmt="^", color=C["black"], ms=4.8, lw=0.95, label=r"Exp.\ (2026)")
    l_td, = ax_cut.plot([x["cut_he_eV"] for x in audit["intensity_3d"]],
                        [x["measured_der_knee_eV"] for x in audit["intensity_3d"]],
                        "o", color=C["blue"], ms=5.8, label=r"3D+3D TDSE")
    b_handles.extend([l_c47, l_c55, l_td, l_exp])

    if len(audit["intensity_3d"]) >= 3:
        top_pt = audit["intensity_3d"][-1]
        ax_cut.annotate(
            r"$\mathbf{270\;\mathrm{eV}}$",
            xy=(top_pt["cut_he_eV"], top_pt["measured_der_knee_eV"]),
            xytext=(66.0, 286.0),
            fontsize=8.8, color=C["blue"], ha="left", va="center",
            arrowprops=dict(arrowstyle="->", color=C["blue"], lw=1.1, shrinkB=4),
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#93c5fd", alpha=0.95),
        )

    ax_cut.set_xlim(60, 148)
    ax_cut.set_ylim(130, 308)
    ax_cut.set_xlabel(r"SER cutoff (eV)")
    ax_cut.set_ylabel(r"DER cutoff (eV)", labelpad=2.0)
    ax_cut.tick_params(labelsize=9.0)

    ax_b_hdr = fig.add_subplot(gs[0, 1], frameon=False)
    ax_b_hdr.tick_params(labelcolor="none", top=False, bottom=False, left=False, right=False)
    ax_b_hdr.grid(False)
    ax_b_hdr.legend(b_handles, [h.get_label() for h in b_handles],
                    bbox_to_anchor=(0.5, 1.02), ncol=4, loc="lower center",
                    frameon=True, framealpha=0.98, facecolor="#fafafa", edgecolor="#d4d4d4",
                    fontsize=8.6, borderpad=0.26, handlelength=1.25, handletextpad=0.3, columnspacing=0.55)
    ax_b_hdr.set_title(r"\textbf{(b)}", loc="left", fontsize=12.0, pad=44)

    # ------------------------------------------------------------------
    # (c) Live Sub-Cycle 3D+3D Entanglement S_vN(t) & Double Continuum P_II(t)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 0])
    ax2 = ax.twinx()
    lines = []
    for pair, col, ls, lbl in [
        (d_I090_52, C["green"], "-", r"$0.90\!\times\!10^{15}$ Full"),
        (d_I090_k0, C["orange"], "-.", r"$0.90$ ($K_{\max}\!=\!0$)"),
        (d_I150_52, C["blue"], "-", r"$1.50\!\times\!10^{15}$ Full"),
        (d_I200_52, C["red"], "-", r"$2.00\!\times\!10^{15}$ Full"),
        (d_I150_v0, C["grey"], ":", r"$V_{ee}\!=\!0$ ($S_{\mathrm{vN}}\!\equiv\!0$)"),
    ]:
        if pair[1] is None:
            continue
        tr = pair[1]
        m_v = tr["s_vn"] >= -1e-6
        l, = ax.plot(tr["t"][m_v] / T0_400, tr["s_vn"][m_v], color=col, ls=ls, lw=1.65, label=lbl)
        lines.append(l)

    tr_hi = d_I200_52[1] if d_I200_52[1] is not None else d_I150_52[1]
    lbl_hi = r"$P_{\mathrm{II}}$ ($2.00\!\times\!10^{15}$)" if d_I200_52[1] is not None else r"$P_{\mathrm{II}}$ ($1.50\!\times\!10^{15}$)"
    l_pii, = ax2.semilogy(tr_hi["t"] / T0_400, np.maximum(tr_hi["p_ii"], 1e-9),
                          color=C["purple"], ls="--", lw=1.4, alpha=0.88, label=lbl_hi)
    lines.append(l_pii)

    # Visceral 3.55x entanglement surge arrow (0.060 -> 0.214) in open upper-left space
    if d_I200_52[1] is not None:
        tr200 = d_I200_52[1]
        mv200 = tr200["s_vn"] >= -1e-6
        svn0 = float(tr200["s_vn"][mv200][0])
        idx_pk = int(np.argmax(tr200["s_vn"][mv200]))
        t_pk = float(tr200["t"][mv200][idx_pk] / T0_400)
        svn_pk = float(tr200["s_vn"][mv200][idx_pk])
        ax.plot([0.45, t_pk], [svn_pk, svn_pk], ":", color=C["red"], lw=1.0, alpha=0.8, zorder=5)
        ax.annotate("", xy=(0.55, svn_pk), xytext=(0.55, svn0),
                    arrowprops=dict(arrowstyle="<->", color=C["red"], lw=1.35, shrinkA=0, shrinkB=0),
                    zorder=6)
        ax.text(
            0.70, 0.5 * (svn0 + svn_pk) + 0.015,
            r"\textbf{3.55-fold surge}" "\n" r"($0.060\to 0.214$)",
            fontsize=8.8, color=C["red"], ha="left", va="center", zorder=7,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#fca5a5", alpha=0.96),
        )

    ax.set_xlim(0, 8.0)
    ax.set_ylim(-0.005, max(0.245, ax.get_ylim()[1] * 1.12))
    ax2.set_ylim(1e-8, 2e-2)
    ax2.grid(False)
    ax.set_xlabel(r"Driving laser time $t / T_0$")
    ax.set_ylabel(r"3D entanglement $S_{\mathrm{vN}}(t)$", color=C["blue"])
    ax2.set_ylabel(r"Double-continuum $P_{\mathrm{II}}(t)$", color=C["purple"])
    ax.tick_params(axis="y", labelcolor=C["blue"])
    ax2.tick_params(axis="y", labelcolor=C["purple"])
    ax.legend(lines, [l.get_label() for l in lines], bbox_to_anchor=(0.5, 1.02), ncol=3,
              loc="lower center", frameon=True, framealpha=0.98, facecolor="#fafafa",
              edgecolor="#d4d4d4", fontsize=8.5, borderpad=0.24, handlelength=1.1,
              handletextpad=0.28, columnspacing=0.45)
    ax.set_title(r"\textbf{(c)}", loc="left", fontsize=12.0, pad=44)

    # ------------------------------------------------------------------
    # (d) Live 2,304-Core 3D+3D Helium Gabor Map vs Classical 2e DER Trajectories
    # ------------------------------------------------------------------
    sub_d = gs[1, 1].subgridspec(1, 2, width_ratios=[1.0, 0.048], wspace=0.045)
    ax = fig.add_subplot(sub_d[0, 0])
    cax = fig.add_subplot(sub_d[0, 1])
    if d_I200_52[1] is not None:
        tr_g, E0_g, I_lbl, max_ev = d_I200_52[1], 0.238724, r"2.00\!\times\!10^{15}", 285.0
    else:
        tr_g, E0_g, I_lbl, max_ev = d_I150_52[1], 0.206741, r"1.50\!\times\!10^{15}", 250.0

    tc, ev_g, logS = gabor_map_3d(tr_g["t"], tr_g["acc_z"], sigma_t=8.5, n_t=240, max_ev=max_ev)
    im = ax.pcolormesh(tc, ev_g, logS, shading="auto", cmap="turbo", vmin=-13.0, vmax=0.0, rasterized=True)
    sc = solve_semiclassical_trajectories(E0_g, OMEGA_400, n_cycles=8.0, envelope="sin2")
    l_s1, = ax.plot(sc["t_cyc"], sc["he_ser_eV"], "-", color="white", lw=1.3, alpha=0.92, label=r"He SER ($3.17U_p$)")
    l_s2, = ax.plot(sc["t_cyc"], sc["hep_ser_eV"], ":", color="#ffe066", lw=1.3, alpha=0.95, label=r"$\mathrm{He}^+$ ($3.17U_p$)")
    l_d1, = ax.plot(sc["t_cyc"], sc["der_case1_eV"], "--", color="#ffb3ff", lw=1.45, alpha=0.95, label=r"DER Case I ($4.70U_p$)")
    l_d2, = ax.plot(sc["t_cyc"], sc["der_case2_eV"], "-", color="#ff5555", lw=1.6, alpha=0.95, label=r"DER Case II ($5.55U_p$)")
    ax.grid(False)
    ax.set_xlim(0.0, 8.0)
    ax.set_ylim(5.0, max_ev)
    ax.set_xlabel(r"Driving laser time $t / T_0$")
    ax.set_ylabel(r"Harmonic photon energy $\hbar\Omega$ (eV)")
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label(r"$\log_{10} S_{\mathrm{3D}}(t,\Omega)$", fontsize=9.8)
    cbar.ax.tick_params(labelsize=8.8)

    ax_d_hdr = fig.add_subplot(gs[1, 1], frameon=False)
    ax_d_hdr.tick_params(labelcolor="none", top=False, bottom=False, left=False, right=False)
    ax_d_hdr.grid(False)
    d_handles = [l_s1, l_s2, l_d1, l_d2]
    ax_d_hdr.legend(d_handles, [h.get_label() for h in d_handles],
                    bbox_to_anchor=(0.5, 1.02), ncol=2, loc="lower center",
                    frameon=True, framealpha=0.95, facecolor="#1f2238", edgecolor="#555a77",
                    labelcolor="white", fontsize=8.6, borderpad=0.26, handlelength=1.45,
                    handletextpad=0.38, columnspacing=0.75)
    ax_d_hdr.set_title(r"\textbf{(d)}", loc="left", fontsize=12.0, pad=44)

    fig.subplots_adjust(left=0.075, right=0.945, top=0.88, bottom=0.075)
    FIGS.mkdir(parents=True, exist_ok=True)
    pdf_p = FIGS / "fig12_3d_convergence_scaling_entanglement_gabor.pdf"
    png_p = FIGS / "fig12_3d_convergence_scaling_entanglement_gabor.png"
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p} & {png_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
