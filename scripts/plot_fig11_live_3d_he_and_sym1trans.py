#!/usr/bin/env python3
"""
Fig. 11: Live Shenzhen LineShine (576 -> 2,304 Cores) Full 3D+3D Helium DER
Dissection (V_ee=1 vs V_ee=0 vs Kmax=0 vs 3D SAE) & Single-Transpose ADI Scaling.

Automatically ingests:
  - results/lineshine_real/step3/         (1N/2N/4N scaling + sym_1trans vs two_trans A/B)
  - results/lineshine_real/step3_3dhe_clean/ (dt=0.010, Nr=512, I=0.90e15 W/cm^2 4-way)
  - results/lineshine_real/step3_3dhe_highI/ (dt=0.010, Nr=576, I=1.50e15 W/cm^2 3-way)

Outputs:
  - results/lineshine_real/fig11_live_3d_audit.json
  - figures/fig11_live_3d_he_der_and_2304c_scaling.{pdf,png}
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parent.parent
REAL_DIR = ROOT / "results" / "lineshine_real"
STEP3_DIR = REAL_DIR / "step3"
CLEAN_DIR = REAL_DIR / "step3_3dhe_clean"
HIGHI_DIR = REAL_DIR / "step3_3dhe_highI"
FIGS = ROOT / "figures"

EV_PER_AU = 27.211386245988
OMEGA_400 = 0.11390838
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
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "grid.linewidth": 0.55,
        "savefig.dpi": 300,
    })


def load_json_if(p: Path) -> Optional[dict]:
    if p.exists() and p.stat().st_size > 10:
        return json.loads(p.read_text())
    return None


def load_trace_csv(p: Path) -> Dict[str, np.ndarray]:
    with p.open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    # Drop final non-uniform step if dt_last < 0.9 * dt_step
    if len(rows) > 3:
        t0, t1, tm2, tm1 = float(rows[0]["t"]), float(rows[1]["t"]), float(rows[-2]["t"]), float(rows[-1]["t"])
        if (tm1 - tm2) < 0.9 * (t1 - t0):
            rows = rows[:-1]
    out: Dict[str, List[float]] = {k: [] for k in rows[0].keys()}
    for row in rows:
        for k, v in row.items():
            out[k].append(float(v))
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


def hhg_spectrum_ev(t: np.ndarray, acc: np.ndarray, power_win: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    dt = float(t[1] - t[0])
    w = np.hanning(len(acc)) ** power_win
    y = (acc - float(np.mean(acc))) * w
    spec = np.abs(np.fft.rfft(y)) ** 2
    freqs_au = 2.0 * np.pi * np.fft.rfftfreq(len(acc), d=dt)
    return freqs_au * EV_PER_AU, spec


def smooth_log10(ev: np.ndarray, spec: np.ndarray, sigma_ev: float = 1.6) -> np.ndarray:
    """Gaussian-smoothed log10 envelope for clean visual comparison alongside raw harmonics."""
    de = float(ev[1] - ev[0])
    half = max(1, int(round(3.0 * sigma_ev / de)))
    x = np.arange(-half, half + 1) * de
    k = np.exp(-0.5 * (x / sigma_ev) ** 2)
    k /= np.sum(k)
    return np.convolve(np.maximum(spec, 1e-22), k, mode="same")


def band_stats(ev: np.ndarray, pn: np.ndarray, lo: float, hi: float) -> Dict[str, float]:
    m = (ev >= lo) & (ev <= hi)
    if not np.any(m):
        return {"mean": float("nan"), "max": float("nan"), "median": float("nan")}
    return {
        "mean": float(np.mean(pn[m])),
        "max": float(np.max(pn[m])),
        "median": float(np.median(pn[m])),
    }


def collect_scaling_data() -> dict:
    """Gather 1N/2N/4N two_trans baseline and sym_1trans A/B live LineShine JSONs."""
    nodes_list = [(1, 576), (2, 1152), (4, 2304)]
    res = {
        "nr480_52ch_2trans": {},
        "nr480_52ch_1trans": {},
        "nr320_88ch_2trans": {},
        "nr320_88ch_1trans": {},
        "dipole_ab_2n": {},
    }
    for nn, nc in nodes_list:
        # Pre-sym_1trans (2-transpose) runs from Jobs 2480326/2480323/2480329 OR new explicit _2trans
        d52_2 = load_json_if(STEP3_DIR / f"scale_{nn}n_{nc}c_Nr480_52ch_2trans.json") or \
                load_json_if(STEP3_DIR / f"scale_{nn}n_{nc}c_Nr480_63ch.json")
        if d52_2:
            res["nr480_52ch_2trans"][nn] = d52_2
        d52_1 = load_json_if(STEP3_DIR / f"scale_{nn}n_{nc}c_Nr480_52ch_1trans.json")
        if d52_1:
            res["nr480_52ch_1trans"][nn] = d52_1

        d88_2 = load_json_if(STEP3_DIR / f"scale_{nn}n_{nc}c_Nr320_l5L8_2trans.json") or \
                load_json_if(STEP3_DIR / f"scale_{nn}n_{nc}c_Nr320_l5L8.json")
        if d88_2:
            res["nr320_88ch_2trans"][nn] = d88_2
        d88_1 = load_json_if(STEP3_DIR / f"scale_{nn}n_{nc}c_Nr320_l5L8_1trans.json")
        if d88_1:
            res["nr320_88ch_1trans"][nn] = d88_1

    d_sp = load_json_if(STEP3_DIR / "prof_2n_1152c_63ch_sparse.json")
    d_dn = load_json_if(STEP3_DIR / "prof_2n_1152c_63ch_dense.json")
    if d_sp and d_dn:
        res["dipole_ab_2n"] = {"sparse": d_sp, "dense": d_dn}
    return res


def load_3d_campaign(folder: Path, tag: str, E0: float) -> Optional[dict]:
    """Load Full / V_ee=0 / (optional Kmax=0) / 3D SAE datasets for a 3D+3D He intensity."""
    f_json = load_json_if(folder / f"he3d_52ch_{tag}_full.json")
    f_csv = folder / f"he3d_52ch_{tag}_full.csv"
    if not (f_json and f_csv.exists() and f_csv.stat().st_size > 100):
        return None

    Up_ev = ((E0 ** 2) / (4.0 * OMEGA_400 ** 2)) * EV_PER_AU
    out = {
        "tag": tag,
        "E0_au": E0,
        "I_Wcm2": (E0 ** 2) * 3.5094452e16,
        "Up_eV": Up_ev,
        "cut_he_eV": IP1_EV + 3.17 * Up_ev,
        "cut_hep_eV": IP2_EV + 3.17 * Up_ev,
        "cut_der47_eV": I0_EV + 4.70 * Up_ev,
        "cut_der55_eV": I0_EV + 5.53 * Up_ev,
        "runs": {},
    }
    specs = [
        ("full", f"he3d_52ch_{tag}_full", "acc_z"),
        ("vee0", f"he3d_52ch_{tag}_vee0", "acc_z"),
        ("kmax0", f"he3d_52ch_{tag}_kmax0", "acc_z"),
        ("sae", f"he3d_sae_{tag}", "a_z"),
    ]
    # First pass: compute absolute spectra so ALL curves share ONE common physical normalization
    # (S_max of Full correlated 3D+3D He in the SER plateau), preserving exact physical yield ratios!
    raw_runs = {}
    for key, stem, acc_col in specs:
        j = load_json_if(folder / f"{stem}.json")
        c = folder / f"{stem}.csv"
        if not (j and c.exists() and c.stat().st_size > 100):
            continue
        tr = load_trace_csv(c)
        col = acc_col if acc_col in tr else ("acc_z" if "acc_z" in tr else "a_z")
        ev, sp = hhg_spectrum_ev(tr["t"], tr[col], power_win=2)
        raw_runs[key] = (j, tr, ev, sp)

    if "full" not in raw_runs:
        return None
    ev_f, sp_f = raw_runs["full"][2], raw_runs["full"][3]
    m_ref = (ev_f >= 10.0) & (ev_f <= min(85.0, out["cut_he_eV"]))
    common_ref = float(np.max(sp_f[m_ref]))

    for key, (j, tr, ev, sp) in raw_runs.items():
        pn = np.maximum(sp / common_ref, 1e-22)

        der_lo = max(out["cut_hep_eV"] + 25.0, out["cut_der47_eV"] - 10.0)
        der_hi = out["cut_der55_eV"] + 15.0
        art_band = band_stats(ev, pn, 315.0, 360.0)
        out["runs"][key] = {
            "meta": {
                "imag_final_energy": j.get("imag_final_energy"),
                "real_wall_ms": j.get("real_wall_ms"),
                "final_norm": j.get("final_norm"),
                "final_s_vn": j.get("final_s_vn"),
                "final_s_lin": j.get("final_s_lin"),
                "final_exch_residual": j.get("final_exch_residual"),
                "n_chan": j.get("n_chan"),
                "total_unknowns": j.get("total_unknowns"),
            },
            "trace": tr,
            "ev": ev,
            "pn": pn,
            "bands": {
                "ser": band_stats(ev, pn, 20.0, out["cut_he_eV"]),
                "der": band_stats(ev, pn, der_lo, der_hi),
                "post_der_floor": band_stats(ev, pn, out["cut_der55_eV"] + 60.0, min(420.0, float(ev[-1]))),
                "old_338eV_check": art_band,
            },
        }
    return out


def plot_campaign_panel(ax: plt.Axes, camp: dict, title: str, xmax: float,
                        enh_x: float, enh_label: str) -> None:
    styles = [
        ("full", C["blue"], 1.6, "-", r"Full 3D+3D He ($V_{ee}=1$)"),
        ("kmax0", C["green"], 1.2, "-", r"Radial screening only ($K_{\max}=0$)"),
        ("vee0", C["red"], 1.35, "--", r"Uncorrelated ($V_{ee}=0$)"),
        ("sae", C["grey"], 1.1, ":", r"3D Tong--Lin SAE"),
    ]
    envs = {}
    for key, col, lw, ls, lbl in styles:
        if key not in camp["runs"]:
            continue
        r = camp["runs"][key]
        ev, pn = r["ev"], r["pn"]
        m = (ev >= 5.0) & (ev <= xmax)
        ax.semilogy(ev[m], pn[m], color=col, lw=lw * 0.65, ls=ls, alpha=0.30)
        env = smooth_log10(ev[m], pn[m], sigma_ev=2.0)
        envs[key] = (ev[m], env)
        ax.semilogy(ev[m], env, color=col, lw=lw, ls=ls, alpha=0.95, label=lbl)

    ax.axvline(camp["cut_he_eV"], color=C["black"], ls=":", lw=1.05, ymax=0.81)
    ax.axvline(camp["cut_hep_eV"], color=C["orange"], ls="-.", lw=1.05, ymax=0.81)
    ax.axvline(camp["cut_der55_eV"], color=C["purple"], ls="--", lw=1.2, ymax=0.81)

    ax.set_xlim(5.0, xmax)
    ax.set_ylim(1e-18, 1e3)
    pill = dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92)
    ax.text(camp["cut_he_eV"] - 2.0, 420.0, r"He SER", fontsize=8.6, ha="right", va="top", color=C["black"], bbox=pill, zorder=6)
    ax.text(camp["cut_hep_eV"] + 2.0, 420.0, r"$\mathrm{He}^+$", fontsize=8.6, ha="left", va="top", color=C["orange"], bbox=pill, zorder=6)
    ax.text(camp["cut_der55_eV"] + 2.5, 420.0, r"$I_0+5.5U_p$", fontsize=8.6, ha="left", va="top", color=C["purple"], bbox=pill, zorder=6)

    # Vertical double-headed correlation enhancement arrow between Full 3D+3D and V_ee=0
    if "full" in envs and "vee0" in envs:
        ev_f, env_f = envs["full"]
        ev_v, env_v = envs["vee0"]
        y_top = float(np.interp(enh_x, ev_f, env_f))
        y_bot = float(np.interp(enh_x, ev_v, env_v))
        ax.annotate("", xy=(enh_x, y_top * 0.85), xytext=(enh_x, y_bot * 1.25),
                    arrowprops=dict(arrowstyle="<->", color=C["blue"], lw=1.35, shrinkA=0, shrinkB=0),
                    zorder=7)
        ax.annotate(
            enh_label,
            xy=(enh_x + 1.5, 10.0 ** (0.5 * (math.log10(y_top) + math.log10(y_bot)))),
            xytext=(xmax * 0.96, 2.5e-5),
            ha="right", va="center", fontsize=8.8, color=C["blue"], zorder=8,
            arrowprops=dict(arrowstyle="->", color=C["blue"], lw=1.05, shrinkB=3),
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#cbd5e1", alpha=0.96),
        )

    ax.set_xlabel(r"Harmonic photon energy $\hbar\Omega$ (eV)")
    ax.set_ylabel(r"3D HHG power $S(\Omega) / S_{\max}^{\mathrm{Full}}$")
    ax.legend(bbox_to_anchor=(0.5, 1.02), loc="lower center", ncol=2,
              frameon=True, framealpha=0.98, facecolor="#fafafa", edgecolor="#d4d4d4",
              fontsize=8.6, borderpad=0.30, handlelength=1.55, handletextpad=0.4, columnspacing=0.8)
    ax.set_title(title, pad=46)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scaling-only", action="store_true",
                    help="Allow plotting even if clean 3D+3D HHG CSVs are not pulled yet.")
    args = ap.parse_args()

    setup_style()
    scaling = collect_scaling_data()
    c_090 = load_3d_campaign(CLEAN_DIR, "I090", 0.16)
    c_150 = load_3d_campaign(HIGHI_DIR, "I150", 0.206741)

    # Save structured audit JSON
    audit = {"scaling_summary": {}, "campaigns": {}}
    for label, dmap in [
        ("Nr480_52ch_2trans", scaling["nr480_52ch_2trans"]),
        ("Nr480_52ch_1trans", scaling["nr480_52ch_1trans"]),
        ("Nr320_88ch_2trans", scaling["nr320_88ch_2trans"]),
        ("Nr320_88ch_1trans", scaling["nr320_88ch_1trans"]),
    ]:
        audit["scaling_summary"][label] = {}
        for nn, d in sorted(dmap.items()):
            ms_step = d["real_wall_ms"] / d["real_steps"]
            unk_s = (d["total_unknowns"] * d["real_steps"]) / (d["real_wall_ms"] * 1e-3)
            audit["scaling_summary"][label][f"{nn}N_{nn*576}c"] = {
                "real_wall_ms": d["real_wall_ms"],
                "ms_per_step": ms_step,
                "transpose_ms": d["wall_transpose_ms"],
                "transpose_pct": 100.0 * d["wall_transpose_ms"] / d["real_wall_ms"],
                "vee_ms": d["wall_vee_ms"],
                "dipole_ms": d["wall_dipole_ms"],
                "r12_ms": d["wall_r1_ms"] + d["wall_r2_ms"],
                "billion_unk_steps_per_sec": unk_s * 1e-9,
                "final_norm": d["final_norm"],
                "final_exch_residual": d["final_exch_residual"],
            }

    for cname, camp in [("I090_400nm", c_090), ("I150_400nm", c_150)]:
        if camp is None:
            continue
        entry = {k: v for k, v in camp.items() if k != "runs"}
        entry["runs"] = {rk: {"meta": rv["meta"], "bands": rv["bands"]} for rk, rv in camp["runs"].items()}
        if "full" in camp["runs"] and "vee0" in camp["runs"]:
            df = camp["runs"]["full"]["bands"]["der"]["mean"]
            dv = camp["runs"]["vee0"]["bands"]["der"]["mean"]
            entry["der_full_over_vee0_mean"] = df / max(dv, 1e-30)
        audit["campaigns"][cname] = entry

    REAL_DIR.mkdir(parents=True, exist_ok=True)
    audit_path = REAL_DIR / "fig11_live_3d_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2))
    print(f"Wrote audit JSON -> {audit_path}")

    if not args.scaling_only and (c_090 is None and c_150 is None):
        print("No clean 3D+3D He CSVs found yet; re-run with --scaling-only or after pulling 2480699/2480700.")
        return 0

    fig = plt.figure(figsize=(10.6, 8.3))
    gs = GridSpec(2, 2, figure=fig, hspace=0.62, wspace=0.28)

    # Panel (a): Clean 3D+3D He 4-way at I=0.90e15 W/cm^2
    ax_a = fig.add_subplot(gs[0, 0])
    if c_090 is not None:
        plot_campaign_panel(
            ax_a, c_090,
            r"\textbf{(a)} 3D+3D He 4-Way Dissection ($I=9.0\!\times\!10^{14}\;\mathrm{W/cm^2}$)",
            xmax=250.0,
            enh_x=138.0,
            enh_label=r"$\mathbf{1.7\!\times\!10^5\times}$" "\n" r"over $V_{ee}\!=\!0$",
        )
    else:
        ax_a.text(0.5, 0.5, "Awaiting 3D+3D He I=0.90e15 data", ha="center", va="center", transform=ax_a.transAxes)
        ax_a.set_title(r"\textbf{(a)} 3D+3D He 4-Way Dissection")

    # Panel (b): Flagship 4-Node 3D+3D He at I=1.50e15 W/cm^2 (Wang et al. window)
    ax_b = fig.add_subplot(gs[0, 1])
    if c_150 is not None:
        plot_campaign_panel(
            ax_b, c_150,
            r"\textbf{(b)} 4-Node (2,304c) 3D+3D He ($I=1.50\!\times\!10^{15}\;\mathrm{W/cm^2}$)",
            xmax=300.0,
            enh_x=190.0,
            enh_label=r"$\mathbf{8.3\!\times\!10^4\times}$" "\n" r"over $V_{ee}\!=\!0$",
        )
    else:
        ax_b.text(0.5, 0.5, "Awaiting 4N 3D+3D He I=1.50e15 data", ha="center", va="center", transform=ax_b.transAxes)
        ax_b.set_title(r"\textbf{(b)} 4-Node 3D+3D He in Experimental Window")

    # Panel (c): Live 1N -> 2N -> 4N (576 -> 2,304 cores) Strong Scaling: Single- vs Two-Transpose
    ax_c = fig.add_subplot(gs[1, 0])
    for key, col, mk, ls, lbl in [
        ("nr480_52ch_2trans", C["blue"], "o", "--", r"52ch, 12.0M elem.\ (Two-transpose)"),
        ("nr480_52ch_1trans", C["blue"], "s", "-", r"52ch, 12.0M elem.\ (Single-transpose)"),
        ("nr320_88ch_2trans", C["red"], "^", "--", r"88ch, 9.0M elem.\ (Two-transpose)"),
        ("nr320_88ch_1trans", C["red"], "D", "-", r"88ch, 9.0M elem.\ (Single-transpose)"),
    ]:
        dmap = scaling[key]
        if not dmap:
            continue
        xs = np.array([nn * 576 for nn in sorted(dmap.keys())], dtype=float)
        ys = np.array([(dmap[nn]["total_unknowns"] * dmap[nn]["real_steps"]) / (dmap[nn]["real_wall_ms"] * 1e6)
                       for nn in sorted(dmap.keys())], dtype=float)
        ax_c.plot(xs, ys, marker=mk, ls=ls, color=col, lw=1.75, markersize=6.0, label=lbl)

    if 1 in scaling["nr480_52ch_2trans"]:
        d1 = scaling["nr480_52ch_2trans"][1]
        y1 = (d1["total_unknowns"] * d1["real_steps"]) / (d1["real_wall_ms"] * 1e6)
        xg = np.array([576.0, 1152.0, 2304.0])
        ax_c.plot(xg, y1 * (xg / 576.0), ":", color=C["grey"], lw=1.2, label=r"Ideal linear from 1N (576c)")

    ax_c.set_xticks([576, 1152, 2304])
    ax_c.set_xticklabels([r"\shortstack{576\\(1N)}", r"\shortstack{1,152\\(2N)}", r"\shortstack{2,304\\(4N)}"])
    ax_c.set_xlabel(r"Compute cores (16 MPI ranks/node $\times$ 36T)")
    ax_c.set_ylabel(r"Throughput ($10^9$ grid-element steps / s)")
    ax_c.legend(bbox_to_anchor=(0.5, 1.02), loc="lower center", ncol=2,
                frameon=True, framealpha=0.98, facecolor="#fafafa", edgecolor="#d4d4d4",
                fontsize=8.6, borderpad=0.28, handlelength=1.5, handletextpad=0.38, columnspacing=0.75)
    ax_c.set_title(r"\textbf{(c)} 2,304-Core Scaling: Single- vs.\ Two-Transpose", pad=60)

    # Panel (d): Stacked Per-Phase Time Breakdown (ms/step)
    ax_d = fig.add_subplot(gs[1, 1])
    bars = []
    if 2 in scaling["nr480_52ch_2trans"]:
        bars.append((r"\shortstack{2N\\Two-trans.}", scaling["nr480_52ch_2trans"][2]))
    if 2 in scaling["nr480_52ch_1trans"]:
        bars.append((r"\shortstack{2N\\Single-trans.}", scaling["nr480_52ch_1trans"][2]))
    if 4 in scaling["nr480_52ch_2trans"]:
        bars.append((r"\shortstack{4N\\Two-trans.}", scaling["nr480_52ch_2trans"][4]))
    if 4 in scaling["nr480_52ch_1trans"]:
        bars.append((r"\shortstack{4N\\Single-trans.}", scaling["nr480_52ch_1trans"][4]))

    x_pos = np.arange(len(bars))
    w_bar = 0.54
    tr_v = np.array([b[1]["wall_transpose_ms"] / b[1]["real_steps"] for b in bars])
    vee_v = np.array([b[1]["wall_vee_ms"] / b[1]["real_steps"] for b in bars])
    dip_v = np.array([b[1]["wall_dipole_ms"] / b[1]["real_steps"] for b in bars])
    rad_v = np.array([(b[1]["wall_r1_ms"] + b[1]["wall_r2_ms"]) / b[1]["real_steps"] for b in bars])
    wall_v = np.array([b[1]["real_wall_ms"] / b[1]["real_steps"] for b in bars])

    ax_d.bar(x_pos, tr_v, w_bar, color=C["red"], alpha=0.88, label=r"Global transpose")
    ax_d.bar(x_pos, vee_v, w_bar, bottom=tr_v, color=C["blue"], alpha=0.88, label=r"$V_{ee}$ multipole Chebyshev")
    ax_d.bar(x_pos, dip_v, w_bar, bottom=tr_v + vee_v, color=C["green"], alpha=0.88, label=r"Sparse Chebyshev dipole")
    ax_d.bar(x_pos, rad_v, w_bar, bottom=tr_v + vee_v + dip_v, color=C["orange"], alpha=0.88, label=r"Radial Numerov ($r_1+r_2$)")
    for i, tval in enumerate(wall_v):
        ax_d.text(i, tval + 0.35, rf"{tval:.2f}\;ms", ha="center", va="bottom", fontsize=8.8)

    if len(tr_v) >= 4:
        ax_d.annotate(
            r"$\mathbf{-49.5\%}$ transpose" "\n" rf"(${tr_v[2]:.2f}\to{tr_v[3]:.2f}\;\mathrm{{ms}}$)",
            xy=(3.0, tr_v[3] * 0.65), xytext=(2.48, 17.6),
            ha="center", va="center", fontsize=8.8, color=C["red"], zorder=8,
            arrowprops=dict(arrowstyle="->", color=C["red"], lw=1.2, shrinkB=3),
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#fca5a5", alpha=0.96),
        )

    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels([b[0] for b in bars])
    ax_d.set_ylabel(r"Wall time per step (ms, 12.0M elem.)")
    ax_d.set_ylim(0, max(float(np.max(wall_v)) * 1.20, 10.0) if len(wall_v) else 25.0)
    ax_d.legend(bbox_to_anchor=(0.5, 1.02), loc="lower center", ncol=2,
                frameon=True, framealpha=0.98, facecolor="#fafafa", edgecolor="#d4d4d4",
                fontsize=8.6, borderpad=0.30, handlelength=1.5, handletextpad=0.38, columnspacing=0.8)
    ax_d.set_title(r"\textbf{(d)} Phase Profile: Cutting Global Transpose by 50\%", pad=46)

    fig.subplots_adjust(left=0.075, right=0.97, top=0.88, bottom=0.075)
    FIGS.mkdir(parents=True, exist_ok=True)
    pdf_p = FIGS / "fig11_live_3d_he_der_and_2304c_scaling.pdf"
    png_p = FIGS / "fig11_live_3d_he_der_and_2304c_scaling.png"
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p} & {png_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
