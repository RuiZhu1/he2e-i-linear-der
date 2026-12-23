#!/usr/bin/env python3
"""
Layer 2 Zero-Trust Audit: Raw LineShine CSV/JSON -> Every Number in Paper 1 (APL CP)
====================================================================================
Reads ONLY the raw solver outputs (.csv and .json) directly from disk
(ZERO reliance on apl_cp_unified_summary.json or fig11_live_3d_audit.json)
and verifies every single numerical value claimed in paper/manuscript_apl_cp.tex
(Abstract, Sec. II, Table I, Sec. III A, Table II, Sec. III B, Table III, Sec. III C,
Conclusions, and Figs. 1-4 captions).

Usage:
  /home/marcelo-group/miniconda3/envs/lcd/bin/python scripts/audit_layer2_raw_to_latex.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "results" / "lineshine_real"
STEP3 = REAL / "step3"
CLEAN = REAL / "step3_3dhe_clean"
HIGHI = REAL / "step3_3dhe_highI"
I200 = REAL / "step3_3dhe_I200"
CONV = REAL / "step3_3dhe_conv"
DAY1 = ROOT / "results" / "day1_manuscript"
NP26 = ROOT / "results" / "natphot2026"

EV_PER_AU = 27.211386245988
OMEGA_400 = 0.11390838
T0_400 = 2.0 * math.pi / OMEGA_400
IP1_EV = 24.5874
IP2_EV = 54.4178
I0_EV = IP1_EV + IP2_EV
PEKERIS_AU = -2.903724377

checks = []


def verify(name: str, computed: float, claimed: float, rel_tol: float = 0.015, abs_tol: float = 1e-12):
    err = abs(computed - claimed)
    scale = max(abs(claimed), 1e-30)
    ok = (err <= abs_tol) or (err / scale <= rel_tol)
    tag = "PASS" if ok else "FAIL"
    checks.append((tag, name, computed, claimed, err / scale))
    print(f"  [{tag}] {name:52s} | raw={computed:12.6g} | paper={claimed:12.6g} | rel={100*err/scale:5.2f}%")


def load_json(p: Path) -> dict:
    return json.loads(p.read_text())


def load_csv(p: Path) -> dict:
    with p.open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) > 3:
        t0, t1 = float(rows[0]["t"]), float(rows[1]["t"])
        tm2, tm1 = float(rows[-2]["t"]), float(rows[-1]["t"])
        if (tm1 - tm2) < 0.9 * (t1 - t0):
            rows = rows[:-1]
    return {k: np.array([float(r[k]) for r in rows], dtype=np.float64) for k in rows[0]}


def hhg_hann2(t: np.ndarray, acc: np.ndarray):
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


def extract_unified_cutoffs(ev: np.ndarray, sp: np.ndarray, E0: float, floor_thr: float) -> dict:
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
        "der_over_ser": float(np.median(pn[m_der]) / np.median(pn[m_ser])),
    }


def solve_classical_cw_simultaneous() -> dict:
    """Exact simultaneous CW classical return maxima (in units of Up),
    interpolating each continuous branch onto a common return-phase grid (zero bin dilation)."""
    ar_grid = np.linspace(0.0, 2.0 * math.pi, 16001)
    ret_cw = {1: np.zeros_like(ar_grid), 2: np.zeros_like(ar_grid), 3: np.zeros_like(ar_grid)}
    prev_tr = {1: None, 2: None, 3: None}
    prev_ek = {1: None, 2: None, 3: None}
    da_scan = 0.002
    ar_full = np.arange(-4.5 * math.pi, 4.5 * math.pi, da_scan)
    cos_full = np.cos(ar_full)
    for ab in np.linspace(-4.5 * math.pi, 2.0 * math.pi, 13001):
        i0_s = int(math.ceil((ab + 0.05 - ar_full[0]) / da_scan))
        ars = ar_full[i0_s:]
        xs = (cos_full[i0_s:] - math.cos(ab)) + math.sin(ab) * (ars - ab)
        idx = np.where(xs[:-1] * xs[1:] <= 0.0)[0]
        found = {}
        for ord_idx, k in enumerate(idx[:3], start=1):
            r = float(ars[k] - xs[k] * da_scan / (xs[k + 1] - xs[k]))
            for _ in range(4):
                fx = (math.cos(r) - math.cos(ab)) + math.sin(ab) * (r - ab)
                dfx = -math.sin(r) + math.sin(ab)
                if abs(dfx) > 1e-14:
                    r -= fx / dfx
            found[ord_idx] = (r, 2.0 * (-math.sin(r) + math.sin(ab)) ** 2)
        for o in (1, 2, 3):
            if o in found:
                r, ek = found[o]
                if prev_tr[o] is not None and abs(r - prev_tr[o]) < 0.15:
                    r0, r1 = (prev_tr[o], r) if prev_tr[o] <= r else (r, prev_tr[o])
                    e0, e1 = (prev_ek[o], ek) if prev_tr[o] <= r else (ek, prev_ek[o])
                    if r1 >= 0.0 and r0 <= 2.0 * math.pi:
                        i0 = int(np.searchsorted(ar_grid, r0, side="left"))
                        i1 = int(np.searchsorted(ar_grid, r1, side="right"))
                        if i1 > i0:
                            g = ar_grid[i0:i1]
                            vals = e0 + (e1 - e0) * (g - r0) / max(r1 - r0, 1e-15)
                            ret_cw[o][i0:i1] = np.maximum(ret_cw[o][i0:i1], vals)
                prev_tr[o], prev_ek[o] = r, ek
            else:
                prev_tr[o], prev_ek[o] = None, None
    ser = float(np.max(ret_cw[1]))
    c12 = float(np.max(np.where((ret_cw[1] > 0) & (ret_cw[2] > 0), ret_cw[1] + ret_cw[2], 0.0)))
    c13 = float(np.max(np.where((ret_cw[1] > 0) & (ret_cw[3] > 0), ret_cw[1] + ret_cw[3], 0.0)))
    return {"ser": ser, "c12": c12, "c13": c13, "c11": 2.0 * ser}


def solve_classical_8cyc(E0: float = 0.238724, n_cycles: int = 8) -> dict:
    """Exact simultaneous 8-cycle sin^2 classical return maxima (zero smax bin dilation)."""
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
        "ser": float(np.max(e1) / Up_au),
        "c12": float(np.max(c12) / Up_au),
        "c13": float(np.max(c13) / Up_au),
        "c11": float(np.max(c11) / Up_au),
    }


def main():
    print("=== PART 1: Laser Constants, Atomic Benchmarks & Sparse Dipole (Sec. II) ===")
    verify("400nm photon energy hbar*omega (eV)", OMEGA_400 * EV_PER_AU, 3.100, rel_tol=0.002)
    verify("400nm optical period T0 (a.u.)", T0_400, 55.16, rel_tol=0.001)
    verify("400nm 8-cycle Tp (a.u.)", 8.0 * T0_400, 441.28, rel_tol=0.001)
    verify("400nm 8-cycle Tp (fs)", 8.0 * T0_400 * 0.024188843265, 10.68, rel_tol=0.002)
    verify("Gabor sigma_t = 1/(3*omega) (a.u.)", 1.0 / (3.0 * OMEGA_400), 2.93, rel_tol=0.003)
    verify("Gabor sigma_t / T0", (1.0 / (3.0 * OMEGA_400)) / T0_400, 0.053, rel_tol=0.003)

    np_sum = load_json(NP26 / "natphot2026_study_summary.json")
    day1 = load_json(DAY1 / "day1_study_summary.json")
    verify("1D+1D full E0 (a.u.)", np_sum["natphot2026_1d_der"]["full_2e"]["imag_final_energy"], -2.90359, rel_tol=1e-4)
    verify("1D SAE E0 (a.u.)", np_sum["natphot2026_1d_der"]["sae_1e"]["imag_final_energy"], -0.90363, rel_tol=1e-4)
    verify("1D SAE sigma (a.u.)", np_sum["natphot2026_1d_der"]["sae_1e"]["sae_sigma"], 0.7196, rel_tol=1e-3)

    l_sw = np_sum["he3d_gs_lmax_sweep"]
    dr_sw = np_sum["he3d_gs_dr_sweep"]
    verify("Fig 1a: lmax=0 E0 (a.u.)", l_sw[0]["energy"], -2.87835, rel_tol=1e-4)
    verify("Fig 1a: lmax=0 dE (meV)", (l_sw[0]["energy"] - PEKERIS_AU) * EV_PER_AU * 1000.0, 690.0, rel_tol=0.005)
    verify("Fig 1a: lmax=5 E0 (a.u.)", l_sw[-1]["energy"], -2.90329, rel_tol=1e-4)
    verify("Fig 1a: lmax=5 dE (meV)", (l_sw[-1]["energy"] - PEKERIS_AU) * EV_PER_AU * 1000.0, 12.0, rel_tol=0.02)
    verify("Fig 1a: lmax=5 rel err (%)", 100.0 * abs(l_sw[-1]["energy"] - PEKERIS_AU) / abs(PEKERIS_AU), 0.015, rel_tol=0.03)
    verify("Fig 1a: dr=0.20 dE (meV)", (dr_sw[0]["energy"] - PEKERIS_AU) * EV_PER_AU * 1000.0, -297.0, rel_tol=0.005)
    verify("Fig 1a: dr=0.16 dE (meV)", (dr_sw[1]["energy"] - PEKERIS_AU) * EV_PER_AU * 1000.0, -82.0, rel_tol=0.005)

    # Independent atomic checks (within 0.02%)
    verify("He+(1s) vs -2.0 Ha rel err (%)", 100.0 * abs(day1["extra_3d_benchmarks"]["he_plus_1s_energy"] - (-2.0)) / 2.0, 0.0019, abs_tol=0.02)
    verify("He 1s2s 3S vs -2.17523 Ha rel err (%)", 100.0 * abs(day1["extra_3d_benchmarks"]["he_triplet_1s2s_energy"] - (-2.17523)) / 2.17523, 0.006, abs_tol=0.02)
    verify("3D Tong-Lin SAE vs -0.903724 Ha rel err (%)", 100.0 * abs(np_sum["he3d_sae_check"]["imag_final_energy"] - (-0.903724377)) / 0.903724377, 0.012, abs_tol=0.008)

    sb = {r["n_chan"]: r for r in np_sum["sparse_dipole_benchmark"]}
    verify("Fig 1b: 52ch dipole speedup", sb[52]["dipole_speedup"], 11.5, rel_tol=0.01)
    verify("Fig 1b: 106ch dipole speedup", sb[106]["dipole_speedup"], 31.5, rel_tol=0.01)
    verify("Fig 1b: 106ch total step speedup", sb[106]["total_speedup"], 5.2, rel_tol=0.01)

    print("\n=== PART 2: Table I Strong Scaling (Raw LineShine step3 JSONs) ===")
    tab1_spec = [
        ("52ch 1N 2-tr", STEP3 / "scale_1n_576c_Nr480_63ch.json",        1, 44.73, 1.00, 1.00, 0.268, 10.47, 3.25, 62.9),
        ("52ch 2N 2-tr", STEP3 / "scale_2n_1152c_Nr480_52ch_2trans.json",2, 19.40, 2.31, 1.15, 0.618,  5.29, 1.66, 56.3),
        ("52ch 2N 1-tr", STEP3 / "scale_2n_1152c_Nr480_52ch_1trans.json",2, 14.77, 3.03, None, 0.811,  5.27, 1.71, 39.5),
        ("52ch 4N 2-tr", STEP3 / "scale_4n_2304c_Nr480_52ch_2trans.json",4, 11.95, 3.74, 0.936,1.003,  2.90, 0.96, 61.1),
        ("52ch 4N 1-tr", STEP3 / "scale_4n_2304c_Nr480_52ch_1trans.json",4,  8.46, 5.29, None, 1.416,  2.85, 0.99, 43.5),
        ("88ch 1N 2-tr", STEP3 / "scale_1n_576c_Nr320_l5L8.json",        1, 39.90, 1.00, 1.00, 0.226, 10.32, 2.31, 63.0),
        ("88ch 2N 2-tr", STEP3 / "scale_2n_1152c_Nr320_l5L8_2trans.json",2, 18.71, 2.13, 1.07, 0.482,  5.13, 1.24, 60.0),
        ("88ch 2N 1-tr", STEP3 / "scale_2n_1152c_Nr320_l5L8_1trans.json",2, 11.99, 3.33, None, 0.752,  5.11, 1.24, 36.0),
        ("88ch 4N 2-tr", STEP3 / "scale_4n_2304c_Nr320_l5L8_2trans.json",4, 10.07, 3.96, 0.991,0.895,  2.75, 0.68, 60.1),
        ("88ch 4N 1-tr", STEP3 / "scale_4n_2304c_Nr320_l5L8_1trans.json",4,  7.40, 5.39, None, 1.218,  2.72, 0.69, 44.3),
    ]
    base_ms = {}
    parsed_sc = {}
    for lbl, fp, nodes, c_ms, c_sp, c_eff, c_tp, c_vee, c_dip, c_trp in tab1_spec:
        j = load_json(fp)
        nst = float(j["real_steps"])
        ms = j["real_wall_ms"] / nst
        vee = j["wall_vee_ms"] / nst
        dip = j["wall_dipole_ms"] / nst
        tr_ms = j["wall_transpose_ms"] / nst
        trp = 100.0 * j["wall_transpose_ms"] / j["real_wall_ms"]
        tp = (j["total_unknowns"] / (ms * 1e-3)) / 1e9
        grp = lbl.split()[0]
        if nodes == 1:
            base_ms[grp] = ms
        sp = base_ms[grp] / ms
        parsed_sc[lbl] = (ms, tr_ms)
        verify(f"Table I {lbl}: ms/step", ms, c_ms, rel_tol=0.003)
        verify(f"Table I {lbl}: Speedup", sp, c_sp, rel_tol=0.005)
        if c_eff is not None:
            verify(f"Table I {lbl}: Efficiency", sp / nodes, c_eff, rel_tol=0.008)
        verify(f"Table I {lbl}: Throughput (1e9)", tp, c_tp, rel_tol=0.005)
        verify(f"Table I {lbl}: V_ee (ms)", vee, c_vee, rel_tol=0.006)
        verify(f"Table I {lbl}: Dip (ms)", dip, c_dip, rel_tol=0.015)
        verify(f"Table I {lbl}: Transp (%)", trp, c_trp, rel_tol=0.005)

    # Paired A/B speedups & 49.5% transpose drop
    verify("Table I 52ch 2N A/B speedup", parsed_sc["52ch 2N 2-tr"][0] / parsed_sc["52ch 2N 1-tr"][0], 1.31, rel_tol=0.008)
    verify("Table I 52ch 4N A/B speedup", parsed_sc["52ch 4N 2-tr"][0] / parsed_sc["52ch 4N 1-tr"][0], 1.41, rel_tol=0.008)
    verify("Table I 88ch 2N A/B speedup", parsed_sc["88ch 2N 2-tr"][0] / parsed_sc["88ch 2N 1-tr"][0], 1.56, rel_tol=0.008)
    verify("Table I 88ch 4N A/B speedup", parsed_sc["88ch 4N 2-tr"][0] / parsed_sc["88ch 4N 1-tr"][0], 1.36, rel_tol=0.008)
    tr_4n_2 = parsed_sc["52ch 4N 2-tr"][1]
    tr_4n_1 = parsed_sc["52ch 4N 1-tr"][1]
    verify("Fig 1d: 4N 2-tr transpose (ms)", tr_4n_2, 7.30, rel_tol=0.005)
    verify("Fig 1d: 4N 1-tr transpose (ms)", tr_4n_1, 3.68, rel_tol=0.005)
    verify("Fig 1d: 4N transpose drop (%)", 100.0 * (tr_4n_2 - tr_4n_1) / tr_4n_2, 49.5, rel_tol=0.005)

    print("\n=== PART 3: Sec. III A Dissection Ratios & Kmax=0 Control ===")
    def spec_of(p: Path, col: str = "acc_z"):
        d = load_csv(p)
        c = col if col in d else ("acc_z" if "acc_z" in d else "a_z")
        return hhg_hann2(d["t"], d[c])

    ev09_f, sp09_f = spec_of(CLEAN / "he3d_52ch_I090_full.csv")
    ev09_k, sp09_k = spec_of(CLEAN / "he3d_52ch_I090_kmax0.csv")
    ev09_v, sp09_v = spec_of(CLEAN / "he3d_52ch_I090_vee0.csv")
    ev09_s, sp09_s = spec_of(CLEAN / "he3d_sae_I090.csv", "a_z")
    Up09 = ((0.160000 ** 2) / (4.0 * OMEGA_400 ** 2)) * EV_PER_AU
    m09 = (ev09_f >= I0_EV + 4.3 * Up09) & (ev09_f <= I0_EV + 5.6 * Up09)
    verify("I=0.90 Full/Vee=0 DER enhancement", float(np.mean(sp09_f[m09]) / np.mean(sp09_v[m09])), 3.04e5, rel_tol=0.005)
    verify("I=0.90 Full/SAE DER enhancement", float(np.mean(sp09_f[m09]) / np.mean(sp09_s[m09])), 1.89e9, rel_tol=0.005)
    verify("I=0.90 Kmax=0/Full DER ratio", float(np.mean(sp09_k[m09]) / np.mean(sp09_f[m09])), 8.66, rel_tol=0.005)

    j09_f = load_json(CLEAN / "he3d_52ch_I090_full.json")
    j09_k = load_json(CLEAN / "he3d_52ch_I090_kmax0.json")
    verify("I=0.90 Kmax=0 E0 (a.u.)", j09_k["imag_final_energy"], -2.88117, rel_tol=1e-4)
    verify("I=0.90 Kmax=0 dE0 vs Full (eV)", (j09_k["imag_final_energy"] - j09_f["imag_final_energy"]) * EV_PER_AU, 0.70, rel_tol=0.01)
    verify("I=0.90 Kmax=0 N(Tp)", j09_k["final_norm"], 0.9647, rel_tol=0.001)

    ev15_f, sp15_f = spec_of(HIGHI / "he3d_52ch_I150_full.csv")
    ev15_v, sp15_v = spec_of(HIGHI / "he3d_52ch_I150_vee0.csv")
    ev15_s, sp15_s = spec_of(HIGHI / "he3d_sae_I150.csv", "a_z")
    Up15 = ((0.206741 ** 2) / (4.0 * OMEGA_400 ** 2)) * EV_PER_AU
    m15 = (ev15_f >= I0_EV + 4.3 * Up15) & (ev15_f <= I0_EV + 5.6 * Up15)
    verify("I=1.50 Full/Vee=0 DER enhancement", float(np.mean(sp15_f[m15]) / np.mean(sp15_v[m15])), 8.99e4, rel_tol=0.005)
    verify("I=1.50 Full/SAE DER enhancement", float(np.mean(sp15_f[m15]) / np.mean(sp15_s[m15])), 1.23e10, rel_tol=0.005)

    ev20_f, sp20_f = spec_of(I200 / "he3d_52ch_I200_full.csv")
    ev20_v, sp20_v = spec_of(I200 / "he3d_52ch_I200_vee0.csv")
    ev20_s, sp20_s = spec_of(I200 / "he3d_sae_I200.csv", "a_z")
    Up20 = ((0.238724 ** 2) / (4.0 * OMEGA_400 ** 2)) * EV_PER_AU
    m20 = (ev20_f >= I0_EV + 4.3 * Up20) & (ev20_f <= I0_EV + 5.6 * Up20)
    verify("I=2.00 Full/Vee=0 DER enhancement", float(np.mean(sp20_f[m20]) / np.mean(sp20_v[m20])), 1.53e4, rel_tol=0.005)
    verify("I=2.00 Full/SAE DER enhancement", float(np.mean(sp20_f[m20]) / np.mean(sp20_s[m20])), 6.16e10, rel_tol=0.005)

    print("\n=== PART 4: Table II (3D Production & Convergence) & Table III (Unified Cutoffs) ===")
    tab2_runs = [
        ("I=0.90 52ch",      CLEAN / "he3d_52ch_I090_full.json",  CLEAN / "he3d_52ch_I090_full.csv",  0.160000, 13.6e6, -2.90698, 0.9751,  66.2, 0.3, 159.6, 1.8, 6.00, 1.69e-9),
        ("I=0.90 88ch",      CONV  / "he3d_88ch_I090_full.json",  CONV  / "he3d_88ch_I090_full.csv",  0.160000, 23.1e6, -2.90709, 0.9758,  68.9, 1.2, 159.6, 0.8, 6.01, 3.79e-9),
        ("I=0.90 52ch fine", CONV  / "he3d_52ch_I090_dr128.json", CONV  / "he3d_52ch_I090_dr128.csv", 0.160000, 21.3e6, -2.90421, 0.9750,  66.2, 0.3, 159.8, 1.9, None, None),
        ("I=1.50 52ch",      HIGHI / "he3d_52ch_I150_full.json",  HIGHI / "he3d_52ch_I150_full.csv",  0.206741, 17.3e6, -2.90698, 0.8678,  91.4, 0.6, 236.8, 2.0, 7.04, 2.58e-9),
        ("I=1.50 88ch",      CONV  / "he3d_88ch_I150_full.json",  CONV  / "he3d_88ch_I150_full.csv",  0.206741, 29.2e6, -2.90709, 0.8675,  94.8, 0.4, 244.1, 1.8, 7.37, 1.36e-9),
        ("I=2.00 52ch",      I200  / "he3d_52ch_I200_full.json",  I200  / "he3d_52ch_I200_full.csv",  0.238724, 21.3e6, -2.90698, 0.7183, 110.7, 0.3, 312.6, 1.5, 7.82, 2.60e-9),
    ]
    c3d = {}
    for lbl, jp, cp, E0, c_el, c_e0, c_nf, c_ser, c_seru, c_der, c_deru, c_up, c_rat in tab2_runs:
        j = load_json(jp)
        ev, sp = spec_of(cp)
        cu = extract_unified_cutoffs(ev, sp, E0, floor_thr=3e-15)
        c3d[lbl] = (j, cu)
        verify(f"Table II {lbl}: Elements", j["total_unknowns"], c_el, rel_tol=0.005)
        verify(f"Table II {lbl}: E0 (a.u.)", j["imag_final_energy"], c_e0, rel_tol=1e-4)
        verify(f"Table II {lbl}: N(Tp)", j["final_norm"], c_nf, rel_tol=0.001)
        verify(f"Table II/III {lbl}: SER (eV)", cu["ser_eV"], c_ser, rel_tol=0.005)
        verify(f"Table II/III {lbl}: SER unc", cu["ser_unc_eV"], c_seru, abs_tol=0.08, rel_tol=0.15)
        verify(f"Table II/III {lbl}: DER (eV)", cu["der_eV"], c_der, rel_tol=0.005)
        verify(f"Table II/III {lbl}: DER unc", cu["der_unc_eV"], c_deru, abs_tol=0.10, rel_tol=0.10)
        if c_up is not None:
            verify(f"Table III {lbl}: (DER-I0)/Up", cu["der_over_Up"], c_up, rel_tol=0.005)
            verify(f"Table III {lbl}: DER/SER", cu["der_over_ser"], c_rat, rel_tol=0.008)

    # Check convergence diffs stated in prose
    verify("I=1.50 52->88ch DER shift (%)", 100.0 * (c3d["I=1.50 88ch"][1]["der_eV"] - c3d["I=1.50 52ch"][1]["der_eV"]) / c3d["I=1.50 52ch"][1]["der_eV"], 3.1, rel_tol=0.03)
    verify("I=1.50 52->88ch SER shift (eV)", c3d["I=1.50 88ch"][1]["ser_eV"] - c3d["I=1.50 52ch"][1]["ser_eV"], 3.4, rel_tol=0.03)

    # Table III 1D+1D rows
    tab3_1d = [
        ("1D I=0.90", DAY1 / "he1d_400nm_I090.csv", 0.160000, 13.42,  72.5, 0.5, 159.3, 1.1, 5.98, 1.53e-10, 0.869),
        ("1D I=1.50", DAY1 / "he1d_400nm_I150.csv", 0.206741, 22.41, 103.0, 0.5, 210.7, 5.6, 5.88, 5.79e-11, 0.512),
        ("1D I=2.00", DAY1 / "he1d_400nm_I200.csv", 0.238724, 29.88, 124.5, 0.5, 248.0, 2.2, 5.65, 2.12e-11, 0.338),
        ("1D I=2.25", NP26 / "np2026_1d_he_full.csv", 0.253204, 33.61, 135.8, 0.9, 272.0, 6.8, 5.74, 9.83e-12, 0.2811),
        ("1D I=3.00", DAY1 / "he1d_400nm_I300.csv", 0.292375, 44.82, 169.4, 0.6, 314.2, 9.6, 5.25, 8.19e-12, None),
    ]
    c1d = {}
    for lbl, cp, E0, c_up_ev, c_ser, c_seru, c_der, c_deru, c_up, c_rat, c_nf in tab3_1d:
        d = load_csv(cp)
        ev, sp = hhg_hann2(d["t"], d["acc"])
        cu = extract_unified_cutoffs(ev, sp, E0, floor_thr=1e-16)
        c1d[lbl] = cu
        verify(f"Table III {lbl}: Up (eV)", cu["Up_eV"], c_up_ev, rel_tol=0.002)
        verify(f"Table III {lbl}: SER (eV)", cu["ser_eV"], c_ser, rel_tol=0.005)
        verify(f"Table III {lbl}: SER unc", cu["ser_unc_eV"], c_seru, abs_tol=0.08, rel_tol=0.15)
        verify(f"Table III {lbl}: DER (eV)", cu["der_eV"], c_der, rel_tol=0.005)
        verify(f"Table III {lbl}: DER unc", cu["der_unc_eV"], c_deru, abs_tol=0.10, rel_tol=0.05)
        verify(f"Table III {lbl}: (DER-I0)/Up", cu["der_over_Up"], c_up, rel_tol=0.005)
        verify(f"Table III {lbl}: DER/SER", cu["der_over_ser"], c_rat, rel_tol=0.008)
        if c_nf is not None and "norm" in d:
            verify(f"Sec III C {lbl}: 1D N(Tp)", float(d["norm"][-1]), c_nf, rel_tol=0.003)

    # 3D vs 1D contrast enhancement ratios (11, 45, 123-fold)
    verify("Sec III C: I=0.90 3D/1D DER contrast ratio", c3d["I=0.90 52ch"][1]["der_over_ser"] / c1d["1D I=0.90"]["der_over_ser"], 11.0, rel_tol=0.02)
    verify("Sec III C: I=1.50 3D/1D DER contrast ratio", c3d["I=1.50 52ch"][1]["der_over_ser"] / c1d["1D I=1.50"]["der_over_ser"], 45.0, rel_tol=0.02)
    verify("Sec III C: I=2.00 3D/1D DER contrast ratio", c3d["I=2.00 52ch"][1]["der_over_ser"] / c1d["1D I=2.00"]["der_over_ser"], 123.0, rel_tol=0.02)

    print("\n=== PART 5: Pulse Waveform, Classical 8-Cycle Limits & Continuous 1D Dial ===")
    # Verify exact E_z(t) = E0 * sin^2(pi t/Tp) * cos(omega t) in BOTH 3D and 1D raw CSVs!
    for lbl_p, fp_p, E0_p in [
        ("3D I=0.90", CLEAN / "he3d_52ch_I090_full.csv", 0.160000),
        ("1D I=2.00", DAY1 / "he1d_400nm_I200.csv",      0.238724),
    ]:
        dp = load_csv(fp_p)
        tp = dp["t"]
        ez_raw = dp["ez"]
        ez_ref = E0_p * (np.sin(math.pi * tp / (8.0 * T0_400)) ** 2) * np.cos(OMEGA_400 * tp)
        verify(f"Eq (4) {lbl_p} max|ez - E0*sin2*cos|", float(np.max(np.abs(ez_raw - ez_ref))), 0.0, abs_tol=1e-12)
        verify(f"Eq (4) {lbl_p} zero pulse area", float(abs(np.trapezoid(ez_raw, tp))), 0.0, abs_tol=1e-11)

    cw = solve_classical_cw_simultaneous()
    verify("CW simultaneous classical SER max (Up)", cw["ser"], 3.17, rel_tol=0.002)
    verify("CW simultaneous classical 1+2 max (Up)", cw["c12"], 4.68, rel_tol=0.002)
    verify("CW simultaneous classical 1+3 max (Up)", cw["c13"], 5.53, rel_tol=0.002)
    verify("CW simultaneous classical 1+1 max (Up)", cw["c11"], 6.35, rel_tol=0.002)

    cl = solve_classical_8cyc()
    verify("8-cycle simultaneous classical SER max (Up)", cl["ser"], 3.17, rel_tol=0.002)
    verify("8-cycle simultaneous classical 1+2 max (Up)", cl["c12"], 4.74, rel_tol=0.002)
    verify("8-cycle simultaneous classical 1+3 max (Up)", cl["c13"], 5.41, rel_tol=0.002)
    verify("8-cycle simultaneous classical 1+1 max (Up)", cl["c11"], 6.34, rel_tol=0.002)
    verify("I=3.00 8-cycle 1+3 limit (eV)", I0_EV + cl["c13"] * c1d["1D I=3.00"]["Up_eV"], 321.5, rel_tol=0.003)

    dial_files = [
        (0.00, NP26 / "np2026_1d_he_vee0.csv",    6.70e-17),
        (0.25, DAY1 / "he1d_400nm_vee025.csv",    3.19e-12),
        (0.50, DAY1 / "he1d_400nm_vee050.csv",    5.76e-12),
        (0.75, DAY1 / "he1d_400nm_vee075.csv",    None),
        (1.00, NP26 / "np2026_1d_he_full.csv",    5.18e-13),
    ]
    dial_means = {}
    dial_meds = {}
    for lam, fp, c_mean in dial_files:
        d = load_csv(fp)
        ev, sp = hhg_hann2(d["t"], d["acc"])
        r_loc = float(np.max(sp[(ev >= 10.0) & (ev <= 145.0)]))
        pn = sp / r_loc
        md = (ev >= 245.0) & (ev <= 280.0)
        dial_means[lam] = float(np.mean(pn[md]))
        dial_meds[lam] = float(np.median(pn[md]))
        if c_mean is not None:
            verify(f"Sec III C dial lam={lam:.2f} mean (245-280)", dial_means[lam], c_mean, rel_tol=0.008)
    verify("Sec III C dial 0->0.25 mean turn-on", dial_means[0.25] / dial_means[0.00], 4.77e4, rel_tol=0.005)
    verify("Sec III C dial 1.0/0.0 mean ratio", dial_means[1.00] / dial_means[0.00], 7.74e3, rel_tol=0.005)
    verify("Sec III C dial 0->0.25 median jump (>1e7)", 1.0 if (dial_meds[0.25] / dial_meds[0.00]) > 1e7 else 0.0, 1.0)

    v_dial = {r["vee_scale"]: r for r in day1["vee_dial"]}
    verify("Sec III C dial lam=0 E0 (a.u.)", v_dial[0.0]["imag_final_energy"], -4.000, rel_tol=0.001)
    verify("Sec III C dial lam=1 E0 (a.u.)", v_dial[1.0]["imag_final_energy"], -2.904, rel_tol=0.001)
    verify("Sec III C dial lam=0 N(Tp)", v_dial[0.0]["final_norm"], 0.9996, rel_tol=0.001)
    verify("Sec III C dial lam=1 N(Tp)", v_dial[1.0]["final_norm"], 0.2811, rel_tol=0.001)

    print("\n=== PART 6: Quantum 2e-SFA Caustics, Dipole-Phase alpha_I, 1+1/1+3 Yield Ratios & Angular Wall ===")
    def exact_2e_caustic(Up_ev: float, family: str) -> float:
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

    for tag, Up_v, c12, c13, c11 in [
        ("I=0.90", Up09, 152.0, 167.9, 183.8),
        ("I=1.50", Up15, 195.1, 218.9, 242.6),
        ("I=2.00", Up20, 230.6, 260.8, 290.8),
    ]:
        verify(f"Sec III B {tag} 2e-SFA 1+2 caustic (eV)", exact_2e_caustic(Up_v, "1+2"), c12, rel_tol=0.002)
        verify(f"Sec III B {tag} 2e-SFA 1+3 caustic (eV)", exact_2e_caustic(Up_v, "1+3"), c13, rel_tol=0.002)
        verify(f"Sec III B {tag} 2e-SFA 1+1 caustic (eV)", exact_2e_caustic(Up_v, "1+1"), c11, rel_tol=0.002)

    # Causal dipole-phase slopes alpha_I at I=2.00 (cross-checking 0.13-0.18 vs 0.44-0.56 x 1e-13 cm^2/W)
    I_AU_WCM2 = 3.5094452e16
    def sfa_alpha_1e13(Up_ev: float, om_ev: float, guess: tuple[complex, complex, complex]) -> float:
        r1, r2 = IP1_EV / Up_ev, IP2_EV / Up_ev
        om_up = om_ev / Up_ev
        def F(z):
            a1, a2, ar = z
            k1 = -(np.cos(ar) - np.cos(a1)) / (ar - a1)
            k2 = -(np.cos(ar) - np.cos(a2)) / (ar - a2)
            return np.array([
                2.0 * (k1 - np.sin(a1)) ** 2 + r1,
                2.0 * (k2 - np.sin(a2)) ** 2 + r2,
                2.0 * (k1 - np.sin(ar)) ** 2 + 2.0 * (k2 - np.sin(ar)) ** 2 + r1 + r2 - om_up,
            ], dtype=np.complex128)
        z = np.array(guess, dtype=np.complex128)
        for _ in range(35):
            fv = F(z)
            if np.max(np.abs(fv)) < 1e-12:
                break
            J = np.zeros((3, 3), dtype=np.complex128)
            for j in range(3):
                dz = np.zeros(3, dtype=np.complex128)
                dz[j] = 1e-7
                J[:, j] = (F(z + dz) - F(z - dz)) / 2e-7
            z -= np.linalg.solve(J, fv)
        a1, a2, ar = z
        def int_kin(a, b):
            k = -(np.cos(b) - np.cos(a)) / (b - a)
            return (2.0 * k * k + 1.0) * (b - a) + 4.0 * k * (np.cos(b) - np.cos(a)) - 0.5 * (np.sin(2.0 * b) - np.sin(2.0 * a))
        dS_dUp = (int_kin(a1, ar) + int_kin(a2, ar)) / OMEGA_400
        dUp_dI = 1.0 / (4.0 * OMEGA_400 * OMEGA_400 * I_AU_WCM2)
        return float(np.real(dS_dUp) * dUp_dI * 1e13)

    verify("Sec III B alpha_I 1+1 at 245 eV (1e-13)", sfa_alpha_1e13(Up20, 244.8, (0.45+0.55j, 0.35+0.85j, 3.8+0.0j)), 0.13, abs_tol=0.01, rel_tol=0.05)
    verify("Sec III B alpha_I 1+1 at 269 eV (1e-13)", sfa_alpha_1e13(Up20, 268.7, (0.45+0.55j, 0.35+0.85j, 4.0+0.0j)), 0.18, abs_tol=0.01, rel_tol=0.05)
    verify("Sec III B alpha_I 1+3 at 150 eV (1e-13)", sfa_alpha_1e13(Up20, 150.0, (-2*math.pi+0.45+0.55j, 0.35+0.85j, 4.1+0.0j)), 0.44, abs_tol=0.01, rel_tol=0.05)
    verify("Sec III B alpha_I 1+3 at 240 eV (1e-13)", sfa_alpha_1e13(Up20, 240.0, (-2*math.pi+0.45+0.55j, 0.35+0.85j, 4.3+0.0j)), 0.56, abs_tol=0.01, rel_tol=0.05)

    # S(1+1)/S(1+3) yield ratios across 1D and 3D + I=2.00 downward slope ratios
    def smooth_env_at(cp: Path, col: str, E0: float, target_ev: float) -> float:
        d = load_csv(cp)
        ev, sp = hhg_hann2(d["t"], d[col])
        Up = ((E0 ** 2) / (4.0 * OMEGA_400 ** 2)) * EV_PER_AU
        ref = float(np.max(sp[(ev >= 10.0) & (ev <= IP1_EV + 3.17 * Up)]))
        env = smooth_lin(ev, sp / ref, 2.0)
        return float(env[int(np.argmin(np.abs(ev - target_ev)))])

    for lbl_r, cp_r, col_r, E0_r, Up_r, c_rat in [
        ("1D I=0.90",      DAY1  / "he1d_400nm_I090.csv",     "acc",   0.160000, Up09, 0.039),
        ("1D I=1.50",      DAY1  / "he1d_400nm_I150.csv",     "acc",   0.206741, Up15, 0.012),
        ("1D I=2.00",      DAY1  / "he1d_400nm_I200.csv",     "acc",   0.238724, Up20, 0.003),
        ("3D 52ch I=0.90", CLEAN / "he3d_52ch_I090_full.csv", "acc_z", 0.160000, Up09, 0.14),
        ("3D 88ch I=0.90", CONV  / "he3d_88ch_I090_full.csv", "acc_z", 0.160000, Up09, 0.19),
        ("3D 52ch I=1.50", HIGHI / "he3d_52ch_I150_full.csv", "acc_z", 0.206741, Up15, 0.31),
        ("3D 88ch I=1.50", CONV  / "he3d_88ch_I150_full.csv", "acc_z", 0.206741, Up15, 0.48),
        ("3D 52ch I=2.00", I200  / "he3d_52ch_I200_full.csv", "acc_z", 0.238724, Up20, 0.47),
    ]:
        y11 = smooth_env_at(cp_r, col_r, E0_r, I0_EV + 6.35 * Up_r)
        y13 = smooth_env_at(cp_r, col_r, E0_r, I0_EV + 5.55 * Up_r)
        verify(f"Sec III B {lbl_r} S(1+1)/S(1+3)", y11 / y13, c_rat, abs_tol=0.008, rel_tol=0.04)

    y20_12 = smooth_env_at(I200 / "he3d_52ch_I200_full.csv", "acc_z", 0.238724, I0_EV + 4.70 * Up20)
    y20_13 = smooth_env_at(I200 / "he3d_52ch_I200_full.csv", "acc_z", 0.238724, I0_EV + 5.55 * Up20)
    y20_c11 = smooth_env_at(I200 / "he3d_52ch_I200_full.csv", "acc_z", 0.238724, 290.8)
    verify("Sec III B I=2.00 S(1+2)/S(291 eV) drop", y20_12 / y20_c11, 18.2, rel_tol=0.015)
    verify("Sec III B I=2.00 S(1+3)/S(291 eV) drop", y20_13 / y20_c11, 6.7, rel_tol=0.015)

    # Angular boundary channel_pops ratios (I=1.50 88ch l=5/l=4 and I=2.00 52ch l=4/l=3)
    def top_single_wave_ratio(jp: Path) -> float:
        j = load_json(jp)
        lmax, Lmax = j["lmax"], j["Lmax"]
        single = {l: 0.0 for l in range(1, lmax + 1)}
        idx = 0
        for L in range(Lmax + 1):
            for l1 in range(lmax + 1):
                for l2 in range(lmax + 1):
                    if L < abs(l1 - l2) or L > l1 + l2 or ((l1 + l2 + L) & 1) != 0:
                        continue
                    if (l1 == 0 and l2 > 0) or (l2 == 0 and l1 > 0):
                        single[max(l1, l2)] += j["channel_pops"][idx]
                    idx += 1
        return single[lmax] / single[lmax - 1]

    r_150_88 = top_single_wave_ratio(CONV / "he3d_88ch_I150_full.json")
    r_200_52 = top_single_wave_ratio(I200 / "he3d_52ch_I200_full.json")
    verify("Sec III A I=1.50 88ch l=5/l=4 ratio", r_150_88, 0.08, abs_tol=0.005, rel_tol=0.05)
    verify("Sec III A I=1.50 88ch l=4/l=5 decay factor", 1.0 / r_150_88, 12.3, rel_tol=0.01)
    verify("Sec III A I=2.00 52ch l=4/l=3 ratio", r_200_52, 0.97, abs_tol=0.01, rel_tol=0.02)

    # Physical Red-Line Gates: Kmax=0 ionization factor & 1D vs 3D SER attribution consistency
    ion_09_f = 1.0 - j09_f["final_norm"]
    ion_09_k = 1.0 - j09_k["final_norm"]
    verify("Red-Line: I=0.90 Full ionization (%)", 100.0 * ion_09_f, 2.49, rel_tol=0.01)
    verify("Red-Line: I=0.90 Kmax=0 ionization (%)", 100.0 * ion_09_k, 3.53, rel_tol=0.01)
    verify("Red-Line: I=0.90 Kmax=0/Full ionization ratio", ion_09_k / ion_09_f, 1.42, rel_tol=0.01)
    verify("Red-Line: 1D - 3D(88ch) SER gap I=0.90 (eV)", c1d["1D I=0.90"]["ser_eV"] - c3d["I=0.90 88ch"][1]["ser_eV"], 3.6, abs_tol=0.15, rel_tol=0.05)
    verify("Red-Line: 1D - 3D(88ch) SER gap I=1.50 (eV)", c1d["1D I=1.50"]["ser_eV"] - c3d["I=1.50 88ch"][1]["ser_eV"], 8.2, abs_tol=0.15, rel_tol=0.03)
    verify("Red-Line: 1D - 3D(52ch) SER gap I=2.00 (eV)", c1d["1D I=2.00"]["ser_eV"] - c3d["I=2.00 52ch"][1]["ser_eV"], 13.8, abs_tol=0.15, rel_tol=0.02)
    verify("Red-Line: 1D - CW SER shift I=2.00 (eV)", c1d["1D I=2.00"]["ser_eV"] - (IP1_EV + 3.17 * Up20), 5.2, abs_tol=0.15, rel_tol=0.04)
    verify("Red-Line: CW - 3D(52ch) SER deficit I=2.00 (eV)", (IP1_EV + 3.17 * Up20) - c3d["I=2.00 52ch"][1]["ser_eV"], 8.6, abs_tol=0.15, rel_tol=0.03)

    # Sec. II D CAP reflectivity, order sweep & Ehrenfest outer-zone floor audit
    verify("Sec II D: 1/R_im^2 amplitude weight (R_im=45.92)", 1.0 / (45.92 ** 2), 4.7e-4, rel_tol=0.02)
    verify("Sec II D: 1/R_im^4 power weight (R_im=45.92)", 1.0 / (45.92 ** 4), 2.3e-7, rel_tol=0.03)
    cap_j = load_json(ROOT / "results" / "cap_3d_sensitivity_audit.json")["runs"]
    verify("Sec II D CAP p=2 DER-band floor", cap_j["quad_p2_w40_v5p5"]["der_band_floor_mean"], 5.1e-10, rel_tol=0.02)
    verify("Sec II D CAP p=3 DER-band floor", cap_j["cubic_p3_w40_v5p5"]["der_band_floor_mean"], 3.8e-13, rel_tol=0.02)
    verify("Sec II D CAP p=4 DER-band floor", cap_j["base_p4_w40_v5p5"]["der_band_floor_mean"], 5.4e-16, rel_tol=0.02)
    verify("Sec II D CAP p=4 L_im=32 DER-band floor", cap_j["w32_p4_v5p5"]["der_band_floor_mean"], 4.8e-16, rel_tol=0.02)
    verify("Sec II D CAP p=4 Vmax=11 DER-band floor", cap_j["vmax2x_p4_w40_v11"]["der_band_floor_mean"], 2.2e-15, rel_tol=0.03)
    verify("Sec II D CAP L_im=32 SER shift (%)", cap_j["w32_p4_v5p5"]["ser_rel_diff_pct"], 0.005, abs_tol=0.0005, rel_tol=0.05)

    n_pass = sum(1 for c in checks if c[0] == "PASS")
    n_fail = sum(1 for c in checks if c[0] == "FAIL")
    print(f"\n=== PAPER 1 LAYER 2 SUMMARY: {n_pass}/{len(checks)} PASSED, {n_fail} FAILED ===")
    if n_fail > 0:
        print("FAILED ITEMS:")
        for c in checks:
            if c[0] == "FAIL":
                print(" ", c)
        sys.exit(1)


if __name__ == "__main__":
    main()
