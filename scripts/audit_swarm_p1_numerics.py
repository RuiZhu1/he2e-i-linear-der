#!/usr/bin/env python3
"""
Paper I (APL Computational Physics) Code-vs-Equation & Numerical Error Verification Suite
=========================================================================================
Cross-checks `src/qprop2e_core.cpp`, `include/numerov_linalg.hpp`, `src/qprop1e_core.cpp`,
`src/tdse2e_1d1d.cpp`, and `scripts/make_apl_cp_figures.py` against every equation and
numerical claim in `paper/manuscript_apl_cp.tex`.

Anti-OOM Protocol (14.8 GiB host, low swap, tightened per @mem-guard):
  - Verifies `/proc/meminfo` (`MemAvailable >= 3,670,016 kB`, 3.50 GiB) before EVERY simulation.
  - Wraps EVERY C++ binary invocation inside `flock -w 1800 /tmp/he2e_sim.lock` and
    `prlimit --as=1610612736` (1.50 GiB hard virtual address cap) with `--threads 6`
    (`OMP_NUM_THREADS=6`).
  - Keeps all 3D+3D grids strictly to `N_chan * Nr^2 <= 2.2e5 << 1.2e6` and 1D+1D grids
    strictly to `Nx <= 401 <= 641`.
  - Saves structured JSON verification report to `results/swarm_audit/p1_error_report.json`
    without touching any existing production files in `results/`.

Usage:
  /home/marcelo-group/miniconda3/envs/lcd/bin/python scripts/audit_swarm_p1_numerics.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.special import sph_harm_y

ROOT = Path(__file__).resolve().parent.parent
BIN_2E = ROOT / "bin" / "qprop2e"
BIN_1D = ROOT / "bin" / "tdse2e_1d1d"
BIN_1E = ROOT / "bin" / "qprop1e"
OUT_DIR = ROOT / "results" / "swarm_audit"
REPORT_PATH = OUT_DIR / "p1_error_report.json"

EV_PER_AU = 27.211386245988
I_AU_WCM2 = 3.5094452e16
OMEGA_400 = 0.11390838
T0_400 = 2.0 * math.pi / OMEGA_400
IP1_EV = 24.5874
IP2_EV = 54.4178
I0_EV = IP1_EV + IP2_EV

MIN_MEM_AVAILABLE_KB = 3_670_016  # 3.50 GiB tightened floor per @mem-guard
MAX_3D_ELEMENTS = 1_200_000
MAX_1D_NX = 641
SIM_THREADS = min(6, max(1, int(os.environ.get("OMP_NUM_THREADS", "6"))))
LOCK_FILE = "/tmp/he2e_sim.lock"
AS_LIMIT_BYTES = 1_610_612_736  # 1.50 GiB tightened cap per @mem-guard


def _already_holds_lock_file(lock_path: str = LOCK_FILE) -> bool:
    """Detect via /proc/self/fd inode matching if an outer `flock` already holds LOCK_FILE."""
    if os.environ.get("HE2E_LOCK_HELD") == "1":
        return True
    if not os.path.exists(lock_path):
        return False
    try:
        target_st = os.stat(lock_path)
        for name in os.listdir("/proc/self/fd"):
            try:
                st = os.stat(f"/proc/self/fd/{name}")
                if st.st_dev == target_st.st_dev and st.st_ino == target_st.st_ino:
                    return True
            except OSError:
                continue
    except OSError:
        pass
    return False


def check_mem_available_kb(require_kb: int = MIN_MEM_AVAILABLE_KB) -> int:
    mem_kb = 0
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                mem_kb = int(line.split()[1])
                break
    if mem_kb < require_kb:
        raise RuntimeError(
            f"Anti-OOM abort: MemAvailable={mem_kb} kB < required {require_kb} kB"
        )
    return mem_kb


def run_oom_safe_cpp(cmd: List[str], label: str) -> Dict[str, Any]:
    """Execute a C++ solver binary inside flock + prlimit --as=1.50GiB with OMP_NUM_THREADS=6."""
    mem_before = check_mem_available_kb()

    # Enforce strict grid-size caps before launching
    if "--Nr" in cmd and str(BIN_2E) in cmd[0]:
        nr = int(cmd[cmd.index("--Nr") + 1])
        lmax = int(cmd[cmd.index("--lmax") + 1]) if "--lmax" in cmd else 2
        Lmax = int(cmd[cmd.index("--Lmax") + 1]) if "--Lmax" in cmd else 0
        n_ch = sum(
            1
            for L in range(Lmax + 1)
            for l1 in range(lmax + 1)
            for l2 in range(lmax + 1)
            if abs(l1 - l2) <= L <= l1 + l2 and ((l1 + l2 + L) % 2 == 0)
        )
        elems = n_ch * nr * nr
        if elems > MAX_3D_ELEMENTS:
            raise RuntimeError(f"3D grid {elems} exceeds local cap {MAX_3D_ELEMENTS}")
    if "--Nx" in cmd and str(BIN_1D) in cmd[0]:
        nx = int(cmd[cmd.index("--Nx") + 1])
        if nx > MAX_1D_NX:
            raise RuntimeError(f"1D+1D Nx={nx} exceeds local cap {MAX_1D_NX}")

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(SIM_THREADS)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["MALLOC_ARENA_MAX"] = "2"

    # Avoid self-deadlock automatically if caller already wrapped Python in `flock /tmp/he2e_sim.lock`
    outer_locked = _already_holds_lock_file(LOCK_FILE)
    prefix = (
        ["prlimit", f"--as={AS_LIMIT_BYTES}"]
        if outer_locked
        else ["flock", "-w", "1800", LOCK_FILE, "prlimit", f"--as={AS_LIMIT_BYTES}"]
    )
    full_cmd = prefix + cmd
    p = subprocess.run(full_cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(
            f"[{label}] failed (rc={p.returncode}):\nCMD: {' '.join(full_cmd)}\n"
            f"STDERR:\n{p.stderr}\nSTDOUT:\n{p.stdout}"
        )
    out = json.loads(p.stdout)
    out["_mem_available_kb_before"] = mem_before
    return out


def load_trace_csv(path: Path) -> Dict[str, np.ndarray]:
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows], dtype=np.float64) for k in rows[0]}


# ============================================================================
# Suite 1: Kato s-Wave Cusp O(dr^4), Multipole W^(k) Quadrature & Dipole Bounds
# ============================================================================
def suite_1_kato_cusp_multipole_and_dipole() -> Dict[str, Any]:
    print("[Suite 1] s-wave Kato nuclear-cusp O(dr^4), W^(k) quadrature & sparse dipole bounds...")
    # 1a. Verify M2 = -2*(I + (h^2/12)*D2) Hermiticity & O(dr^4) vs O(dr^2) on He+(1s) (Z=2)
    Z = 2.0
    exact_e = -0.5 * Z * Z  # -2.0 Ha
    errs_with_cusp = []
    errs_no_cusp = []
    hs = [0.20, 0.10, 0.05]
    Rbox = 16.0
    for h in hs:
        Nr = int(round(Rbox / h))
        r = (np.arange(Nr) + 1.0) * h
        inv_h2 = 1.0 / (h * h)
        for use_cusp, bucket in [(True, errs_with_cusp), (False, errs_no_cusp)]:
            D2 = np.diag(np.full(Nr, -2.0 * inv_h2))
            D2 += np.diag(np.full(Nr - 1, inv_h2), 1) + np.diag(np.full(Nr - 1, inv_h2), -1)
            if use_cusp:
                Zh = Z * h
                D2[0, 0] = -2.0 * inv_h2 * (1.0 - Zh / (12.0 - 10.0 * Zh))
            M2 = -2.0 * (np.eye(Nr) + (h * h / 12.0) * D2)
            T = np.linalg.solve(M2, D2)
            # Check exact matrix symmetry of T = M2^{-1} D2
            sym_err = float(np.max(np.abs(T - T.T)))
            assert sym_err < 1e-11, f"Numerov kinetic operator non-symmetric: {sym_err}"
            H = T + np.diag(-Z / r)
            e0 = float(np.linalg.eigvalsh(H)[0])
            bucket.append(abs(e0 - exact_e))

    order_cusp_1 = math.log2(errs_with_cusp[0] / errs_with_cusp[1])
    order_cusp_2 = math.log2(errs_with_cusp[1] / errs_with_cusp[2])
    order_nocusp = math.log2(errs_no_cusp[0] / errs_no_cusp[2]) / 2.0
    assert order_cusp_2 > 3.7, f"Expected O(dr^4) with Kato cusp, got {order_cusp_2:.3f}"
    assert order_nocusp < 2.3, f"Expected O(dr^2) degradation without cusp, got {order_nocusp:.3f}"

    # Cross-check C++ qprop1e against Bauer & Koval (2006) H(1s) at dr=0.20, Nr=1000
    bk_res = run_oom_safe_cpp(
        [
            str(BIN_1E), "--dim", "34", "--Nr", "1000", "--L", "1", "--dr", "0.2",
            "--Z", "1.0", "--pulse", "none", "--init", "1s",
            "--imag-steps", "1600", "--imag-dt", "0.05", "--threads", str(SIM_THREADS),
        ],
        "qprop1e_H1s_bk2006",
    )
    bk_ref = -0.5001510772159702
    bk_err = abs(bk_res["imag_final_energy"] - bk_ref)
    assert bk_err < 1e-13, f"H(1s) Kato-cusp mismatch vs BK2006: {bk_err}"

    # 1b. Verify coupled channel counts (52 for (4,6), 88 for (5,8))
    for lm, Lm, expected_nc in [(4, 6, 52), (5, 8, 88)]:
        wk_chk = run_oom_safe_cpp(
            [str(BIN_2E), "--Nr", "4", "--lmax", str(lm), "--Lmax", str(Lm), "--Kmax", "0", "--print-wk"],
            f"chan_count_l{lm}_L{Lm}",
        )
        assert len(wk_chk["channels"]) == expected_nc

    # 1c. Cross-check W^(k) and D^(1), D^(2) against independent 2D spherical-harmonic quadrature
    lmax_q, Lmax_q = 2, 3
    wk_out = run_oom_safe_cpp(
        [str(BIN_2E), "--Nr", "4", "--lmax", str(lmax_q), "--Lmax", str(Lmax_q), "--print-wk"],
        "print_wk_l2_L3",
    )
    chans = [tuple(c) for c in wk_out["channels"]]
    nc = len(chans)

    n_th, n_ph = 24, 48
    mu, w_mu = np.polynomial.legendre.leggauss(n_th)
    th = np.arccos(mu)
    ph = np.linspace(0.0, 2.0 * np.pi, n_ph, endpoint=False)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    W_ang = np.outer(w_mu, np.full(n_ph, 2.0 * np.pi / n_ph))

    # Build coupled bipolar spherical harmonics Y_{l1,l2}^{L,0} directly on S^2 x S^2?
    # Better: compute single-electron integrals on S^2 and sum with independent sympy/Racah CGs,
    # OR build uncoupled states and project! Let's compute 1e Y_{lm} integrals on S^2 directly:
    Y_tbl = {}
    for l in range(2 * lmax_q + 1):
        for m in range(-l, l + 1):
            Y_tbl[(l, m)] = sph_harm_y(l, m, TH, PH)

    def cg_indep(j1: int, m1: int, j2: int, m2: int, J: int, M: int) -> float:
        # Independent projection of Y_{j1,m1}(Omega) Y_{j2,m2}(Omega)? No, two different angles!
        # Use Racah sum in Python math.factorial for exact independent CG
        if m1 + m2 != M or J < abs(j1 - j2) or J > j1 + j2:
            return 0.0
        if abs(m1) > j1 or abs(m2) > j2 or abs(M) > J:
            return 0.0
        f = math.factorial
        pre = math.sqrt(
            (2 * J + 1)
            * f(J + j1 - j2) * f(J - j1 + j2) * f(j1 + j2 - J) / f(j1 + j2 + J + 1)
            * f(J + M) * f(J - M) * f(j1 - m1) * f(j1 + m1) * f(j2 - m2) * f(j2 + m2)
        )
        tmin = max(0, j2 - J - m1, j1 - J + m2)
        tmax = min(j1 + j2 - J, j1 - m1, j2 + m2)
        s = 0.0
        for t in range(tmin, tmax + 1):
            den = (
                f(t) * f(j1 + j2 - J - t) * f(j1 - m1 - t)
                * f(j2 + m2 - t) * f(J - j2 + m1 + t) * f(J - j1 - m2 + t)
            )
            s += ((-1.0) ** t) / den
        return pre * s

    max_wk_quad_err = 0.0
    for k, flat in enumerate(wk_out["W_k"]):
        Wk_cpp = np.array(flat, dtype=float).reshape(nc, nc)
        pref = 4.0 * np.pi / (2 * k + 1)
        # 1e integrals M^{(k,q)}_{(l,m),(lp,mp)} = \int Y_{lm}^* Y_{kq} Y_{lp,mp} dOmega
        Mkq = {}
        for q in range(-k, k + 1):
            Ykq = Y_tbl[(k, q)]
            for l in range(lmax_q + 1):
                for m in range(-l, l + 1):
                    for lp in range(lmax_q + 1):
                        mp = m - q
                        if abs(mp) <= lp:
                            Mkq[(q, l, m, lp, mp)] = np.sum(
                                Y_tbl[(l, m)].conj() * Ykq * Y_tbl[(lp, mp)] * W_ang
                            )
        Wk_py = np.zeros((nc, nc), dtype=float)
        for a, (l1, l2, L) in enumerate(chans):
            for b, (l1p, l2p, Lp) in enumerate(chans):
                val = 0.0j
                for m1 in range(-l1, l1 + 1):
                    m2 = -m1
                    if abs(m2) > l2:
                        continue
                    cga = cg_indep(l1, m1, l2, m2, L, 0)
                    if cga == 0.0:
                        continue
                    for m1p in range(-l1p, l1p + 1):
                        m2p = -m1p
                        if abs(m2p) > l2p:
                            continue
                        q = m1p - m1
                        if abs(q) > k:
                            continue
                        cgb = cg_indep(l1p, m1p, l2p, m2p, Lp, 0)
                        if cgb == 0.0:
                            continue
                        # P_k = 4pi/(2k+1) sum_q Y_{kq}^*(1) Y_{kq}(2)
                        i1 = np.conj(Mkq[(q, l1p, m1p, l1, m1)])
                        i2 = Mkq[(q, l2, m2, l2p, m2p)]
                        val += pref * cga * cgb * i1 * i2
                Wk_py[a, b] = float(np.real(val))
        max_wk_quad_err = max(max_wk_quad_err, float(np.max(np.abs(Wk_cpp - Wk_py))))

    assert max_wk_quad_err < 1e-13, f"W^(k) quadrature mismatch: {max_wk_quad_err}"

    # Build D1, D2 via quadrature on (lmax=4, Lmax=6 -> 52 channels) to verify spectral norm <= 1 & nnz/row <= 8
    ch52 = [tuple(c) for c in run_oom_safe_cpp(
        [str(BIN_2E), "--Nr", "4", "--lmax", "4", "--Lmax", "6", "--Kmax", "0", "--print-wk"],
        "ch52_dipole_audit",
    )["channels"]]
    cos_1e = {}
    for l in range(5):
        Y_lm = {m: sph_harm_y(l, m, TH, PH) for m in range(-l, l + 1)}
        for lp in range(5):
            for m in range(-min(l, lp), min(l, lp) + 1):
                cos_1e[(l, lp, m)] = float(np.real(np.sum(
                    Y_lm[m].conj() * np.cos(TH) * sph_harm_y(lp, m, TH, PH) * W_ang
                )))
    D1 = np.zeros((52, 52))
    D2 = np.zeros((52, 52))
    has_delta_L_zero = False
    for a, (l1, l2, L) in enumerate(ch52):
        for b, (l1p, l2p, Lp) in enumerate(ch52):
            v1, v2 = 0.0, 0.0
            if l2 == l2p:
                for m1 in range(-min(l1, l1p), min(l1, l1p) + 1):
                    if abs(m1) <= l2:
                        v1 += cg_indep(l1, m1, l2, -m1, L, 0) * cg_indep(l1p, m1, l2, -m1, Lp, 0) * cos_1e[(l1, l1p, m1)]
            if l1 == l1p:
                for m2 in range(-min(l2, l2p), min(l2, l2p) + 1):
                    if abs(m2) <= l1:
                        v2 += cg_indep(l1, -m2, l2, m2, L, 0) * cg_indep(l1, -m2, l2p, m2, Lp, 0) * cos_1e[(l2, l2p, m2)]
            if abs(v1) > 1e-14:
                D1[a, b] = v1
                if L == Lp:
                    has_delta_L_zero = True
            if abs(v2) > 1e-14:
                D2[a, b] = v2
                if L == Lp:
                    has_delta_L_zero = True

    norm_D1 = float(np.linalg.norm(D1, ord=2))
    norm_D2 = float(np.linalg.norm(D2, ord=2))
    max_nnz_per_row = int(np.max(np.sum((np.abs(D1) + np.abs(D2)) > 1e-14, axis=1)))
    assert not has_delta_L_zero, "Delta L = 0 dipole coupling must vanish identically in M_L = 0"
    assert norm_D1 <= 1.0 + 1e-14 and norm_D2 <= 1.0 + 1e-14
    assert max_nnz_per_row <= 8

    return {
        "passed": True,
        "he_plus_1s_err_with_kato_cusp": errs_with_cusp,
        "he_plus_1s_err_without_kato_cusp": errs_no_cusp,
        "kato_cusp_spatial_order_020_to_010": order_cusp_1,
        "kato_cusp_spatial_order_010_to_005": order_cusp_2,
        "no_cusp_degraded_spatial_order": order_nocusp,
        "qprop1e_H1s_vs_BK2006_abs_err": bk_err,
        "multipole_Wk_vs_2D_quadrature_max_err": max_wk_quad_err,
        "dipole_52ch_spectral_norm_D1": norm_D1,
        "dipole_52ch_spectral_norm_D2": norm_D2,
        "dipole_52ch_max_neighbors_per_channel": max_nnz_per_row,
        "dipole_delta_L_zero_forbidden_verified": not has_delta_L_zero,
    }


# ============================================================================
# Suites 2, 3, 4: Strang O(dt^2), sparse_cheb vs dense_cn, sym_1trans vs two_trans
# ============================================================================
def suites_2_3_4_3d_propagation_accuracy() -> Dict[str, Any]:
    print("[Suites 2-4] 3D+3D Strang O(dt^2) slope, sparse_cheb vs dense_cn, sym_1trans vs two_trans + MPI...")
    # Identical OOM-safe 3D+3D correlated helium test:
    # Nr=60, dr=0.20, lmax=2, Lmax=3 => N_chan=15, N_chan*Nr^2 = 54,000 << 1.2e6!
    # 1-cycle 400 nm pulse (T0 = 55.16 a.u.) -> let's use omega_test = 0.2 * pi (T0 = 10.0 a.u., 2 cycles => Tp = 20.0 a.u.)
    # OR exact 400 nm omega = 0.11390838 with explicit physical duration T = 32.0 a.u. (divisible by 0.04, 0.02, 0.01, 0.0025)!
    #Wait: using --cycles 2 with --omega 0.11390838 and --steps = round(32.0 / dt) fixes the EXACT physical endpoint T = 32.0 a.u.
    # across ALL dt values without ceil(Tp/dt) rounding differences!
    Nr, dr, lmax, Lmax = 56, 0.20, 2, 3
    T_phys = 24.0  # a.u., exact integer multiple of 0.04, 0.02, 0.01, 0.0025 (600, 1200, 2400, 9600 steps)
    sample_dt = 0.20
    E0 = 0.18

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        gs_ckpt = tmp_p / "he3d_gs.ckpt"
        gs_res = run_oom_safe_cpp(
            [
                str(BIN_2E), "--Nr", str(Nr), "--dr", str(dr), "--Z", "2.0", "--S", "0",
                "--lmax", str(lmax), "--Lmax", "0", "--imag-steps", "1200", "--imag-dt", "0.008",
                "--E0", "0.0", "--threads", str(SIM_THREADS), "--save-ckpt", str(gs_ckpt),
            ],
            "suite2_gs_prep",
        )

        def run_case(dt: float, dip_mode: str = "sparse_cheb", rad_mode: str = "sym_1trans",
                     emu_mpi: int = 1, tag: str = "") -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
            steps = int(round(T_phys / dt))
            samp_every = int(round(sample_dt / dt))
            assert abs(steps * dt - T_phys) < 1e-12 and abs(samp_every * dt - sample_dt) < 1e-12
            csv_p = tmp_p / f"tr_{tag}_{dip_mode}_{rad_mode}_dt{dt:.4f}_r{emu_mpi}.csv"
            out = run_oom_safe_cpp(
                [
                    str(BIN_2E), "--Nr", str(Nr), "--dr", str(dr), "--Z", "2.0", "--S", "0",
                    "--lmax", str(lmax), "--Lmax", str(Lmax),
                    "--load-ckpt", str(gs_ckpt),
                    "--pulse", "sin2", "--omega", str(OMEGA_400), "--E0", str(E0), "--cycles", "2",
                    "--dt", str(dt), "--steps", str(steps),
                    "--dipole-mode", dip_mode, "--radial-mode", rad_mode,
                    "--emulate-mpi", str(emu_mpi), "--threads", str(SIM_THREADS),
                    "--sample-every", str(samp_every), "--ent-every", "0",
                    "--trace-csv", str(csv_p),
                ],
                f"suite2_{tag}_{dip_mode}_{rad_mode}_{dt}",
            )
            return out, load_trace_csv(csv_p)

        # Suite 2: Strang dt = 0.04, 0.02, 0.01 vs fine reference dt_ref = 0.0025
        res_ref, tr_ref = run_case(0.0025, tag="ref")
        dts = [0.04, 0.02, 0.01]
        dt_runs = {}
        err_dz, err_az, err_efin = [], [], []
        for dt in dts:
            r_dt, tr_dt = run_case(dt, tag="strang")
            dt_runs[dt] = (r_dt, tr_dt)
            assert np.max(np.abs(tr_dt["t"] - tr_ref["t"])) < 1e-11
            err_dz.append(float(np.max(np.abs(tr_dt["dip_z"] - tr_ref["dip_z"]))))
            err_az.append(float(np.max(np.abs(tr_dt["acc_z"] - tr_ref["acc_z"]))))
            err_efin.append(abs(r_dt["final_energy"] - res_ref["final_energy"]))

        slope_dz_1 = math.log2(err_dz[0] / err_dz[1])
        slope_dz_2 = math.log2(err_dz[1] / err_dz[2])
        slope_az_1 = math.log2(err_az[0] / err_az[1])
        slope_az_2 = math.log2(err_az[1] / err_az[2])
        slope_e_2 = math.log2(err_efin[1] / err_efin[2])
        assert 1.90 <= slope_dz_2 <= 2.10, f"Strang dip_z slope off O(dt^2): {slope_dz_2}"
        assert 1.90 <= slope_az_2 <= 2.10, f"Strang acc_z slope off O(dt^2): {slope_az_2}"

        # Suite 3: sparse_cheb vs dense_cn at dt = 0.04, 0.02, 0.01
        cn_diffs_dz, cn_diffs_az = [], []
        cn_unitarity_drifts = []
        for dt in dts:
            r_cn, tr_cn = run_case(dt, dip_mode="dense_cn", tag="cn")
            _, tr_sp = dt_runs[dt]
            cn_diffs_dz.append(float(np.max(np.abs(tr_cn["dip_z"] - tr_sp["dip_z"]))))
            cn_diffs_az.append(float(np.max(np.abs(tr_cn["acc_z"] - tr_sp["acc_z"]))))
            cn_unitarity_drifts.append(r_cn["max_unitarity_drift"])

        cn_vs_cheb_slope_dz = math.log2(cn_diffs_dz[1] / cn_diffs_dz[2])
        cn_vs_cheb_slope_az = math.log2(cn_diffs_az[1] / cn_diffs_az[2])
        sig_az = float(np.max(np.abs(tr_ref["acc_z"])))
        rel_cn_cheb_az_dt001 = cn_diffs_az[-1] / sig_az
        assert 1.95 <= cn_vs_cheb_slope_az <= 2.05, f"dense_cn vs sparse_cheb slope != 2: {cn_vs_cheb_slope_az}"
        assert rel_cn_cheb_az_dt001 < 1e-4
        assert max(cn_unitarity_drifts) < 1e-12

        # Suite 4: sym_1trans (1-rank and 4-rank MPI) vs two_trans (1-rank) at dt = 0.02
        r_1tr, tr_1tr = dt_runs[0.02]
        r_2tr, tr_2tr = run_case(0.02, rad_mode="two_trans", emu_mpi=1, tag="2tr")
        r_mpi4, tr_mpi4 = run_case(0.02, rad_mode="sym_1trans", emu_mpi=4, tag="mpi4")

        diff_1v2_dz = float(np.max(np.abs(tr_1tr["dip_z"] - tr_2tr["dip_z"])))
        diff_1v2_az = float(np.max(np.abs(tr_1tr["acc_z"] - tr_2tr["acc_z"])))
        diff_1v2_e = abs(r_1tr["final_energy"] - r_2tr["final_energy"])
        diff_mpi4_az = float(np.max(np.abs(tr_mpi4["acc_z"] - tr_2tr["acc_z"])))
        diff_mpi4_e = abs(r_mpi4["final_energy"] - r_2tr["final_energy"])

        assert diff_1v2_dz < 1e-13 and diff_1v2_az < 1e-13 and diff_1v2_e < 1e-13
        assert diff_mpi4_az < 1e-13 and diff_mpi4_e < 1e-13

    return {
        "suite_2_strang_dt2_3d": {
            "passed": True,
            "grid": {"Nr": Nr, "dr": dr, "lmax": lmax, "Lmax": Lmax, "n_chan": 15, "elements": 15 * Nr * Nr},
            "gs_energy_au": gs_res["imag_final_energy"],
            "dt_values": dts,
            "dt_ref": 0.0025,
            "max_err_dip_z": err_dz,
            "max_err_acc_z": err_az,
            "abs_err_final_energy": err_efin,
            "convergence_order_dip_z": [slope_dz_1, slope_dz_2],
            "convergence_order_acc_z": [slope_az_1, slope_az_2],
            "convergence_order_energy_002_to_001": slope_e_2,
        },
        "suite_3_sparse_cheb_vs_dense_cn": {
            "passed": True,
            "dt_values": dts,
            "max_abs_diff_dip_z": cn_diffs_dz,
            "max_abs_diff_acc_z": cn_diffs_az,
            "rel_diff_acc_z_at_dt001": rel_cn_cheb_az_dt001,
            "order_dip_z_002_to_001": cn_vs_cheb_slope_dz,
            "order_acc_z_002_to_001": cn_vs_cheb_slope_az,
            "max_unitarity_drift_dense_cn": max(cn_unitarity_drifts),
            "max_unitarity_drift_sparse_cheb": dt_runs[0.01][0]["max_unitarity_drift"],
        },
        "suite_4_sym_1trans_vs_two_trans": {
            "passed": True,
            "max_abs_diff_dip_z_1rank": diff_1v2_dz,
            "max_abs_diff_acc_z_1rank": diff_1v2_az,
            "abs_diff_final_energy_1rank": diff_1v2_e,
            "max_abs_diff_acc_z_mpi4_vs_2trans": diff_mpi4_az,
            "abs_diff_final_energy_mpi4_vs_2trans": diff_mpi4_e,
            "final_exch_residual_sym_1trans": r_1tr["final_exch_residual"],
            "final_exch_residual_mpi4": r_mpi4["final_exch_residual"],
        },
    }


# ============================================================================
# Suites 5 & 6: Low-Mem V_ee vs Full Table, Unitarity, CAP & Exchange Symmetry
# ============================================================================
def suites_5_6_vee_norm_cap_symmetry() -> Dict[str, Any]:
    print("[Suites 5-6] Low-memory V_ee vs full table, unitarity, quartic CAP & S=0/S=1 exchange symmetry...")
    # Suite 5: low_mem V_ee + 2 MPI slabs vs serial precomputed full Jacobi table
    cmp_vee = run_oom_safe_cpp(
        [
            str(BIN_2E), "--Nr", "48", "--dr", "0.20", "--Z", "2.0", "--S", "0",
            "--lmax", "2", "--Lmax", "2", "--omega", str(OMEGA_400), "--E0", "0.16",
            "--cycles", "2", "--dt", "0.02", "--steps", "120",
            "--imag-steps", "300", "--imag-dt", "0.02",
            "--threads", str(SIM_THREADS), "--emulate-mpi", "2",
            "--vee-mode", "low_mem", "--compare-vee-table",
        ],
        "suite5_lowmem_vs_table",
    )
    assert cmp_vee["compare_max_abs_psi"] < 1e-13 and cmp_vee["compare_l2_rel_psi"] < 1e-13

    # Suite 6a: Triplet S=1 antisymmetric exchange-symmetry conservation & unitarity (no CAP)
    trip_res = run_oom_safe_cpp(
        [
            str(BIN_2E), "--Nr", "56", "--dr", "0.20", "--Z", "2.0", "--S", "1",
            "--lmax", "2", "--Lmax", "2", "--imag-width", "0.0",
            "--omega", str(OMEGA_400), "--E0", "0.14", "--cycles", "2",
            "--dt", "0.02", "--steps", "160",
            "--imag-steps", "500", "--imag-dt", "0.015",
            "--threads", str(SIM_THREADS),
        ],
        "suite6_triplet_unitary",
    )
    assert trip_res["max_unitarity_drift"] < 1e-12
    assert trip_res["final_exch_residual"] < 1e-13

    # Suite 6b: Quartic CAP (p=4) norm monotonicity & exchange symmetry under strong ionization
    with tempfile.TemporaryDirectory() as tmp:
        cap_csv = Path(tmp) / "cap_trace.csv"
        cap_res = run_oom_safe_cpp(
            [
                str(BIN_2E), "--Nr", "100", "--dr", "0.20", "--Z", "2.0", "--S", "0",
                "--lmax", "2", "--Lmax", "3",
                "--imag-width", "8.0", "--imag-vmax", "4.0", "--imag-order", "4",
                "--pulse", "sin2", "--omega", str(OMEGA_400), "--E0", "0.24", "--cycles", "3",
                "--dt", "0.02", "--imag-steps", "500", "--imag-dt", "0.015",
                "--sample-every", "10", "--ent-every", "10",
                "--threads", str(SIM_THREADS), "--trace-csv", str(cap_csv),
            ],
            "suite6_quartic_cap_absorption",
        )
        tr_cap = load_trace_csv(cap_csv)
        norms = tr_cap["norm"]
        max_norm_increase = float(np.max(np.diff(norms)))
        exch_vals = tr_cap["exch_residual"][tr_cap["exch_residual"] >= 0.0]
        max_exch_under_cap = float(np.max(exch_vals))
        assert max_norm_increase < 1e-12, f"Non-monotonic CAP norm increase: {max_norm_increase}"
        assert norms[-1] < 0.995, f"Expected measurable CAP absorption, got N_end={norms[-1]}"
        assert max_exch_under_cap < 1e-13

    return {
        "suite_5_vee_low_mem_vs_table": {
            "passed": True,
            "max_abs_psi_diff": cmp_vee["compare_max_abs_psi"],
            "l2_rel_psi_diff": cmp_vee["compare_l2_rel_psi"],
            "vee_aux_bytes": cmp_vee["vee_aux_bytes"],
        },
        "suite_6_unitarity_cap_and_exchange": {
            "passed": True,
            "triplet_S1_unitarity_drift": trip_res["max_unitarity_drift"],
            "triplet_S1_exch_residual": trip_res["final_exch_residual"],
            "quartic_cap_final_norm": float(norms[-1]),
            "quartic_cap_max_step_norm_increase": max_norm_increase,
            "quartic_cap_max_exch_residual": max_exch_under_cap,
        },
    }


# ============================================================================
# Suite 7: Ehrenfest Acceleration vs d^2<z>/dt^2 & Independent Python RK4
# ============================================================================
def suite_7_ehrenfest_and_independent_rk4() -> Dict[str, Any]:
    print("[Suite 7] Ehrenfest acceleration vs d^2<z>/dt^2 & independent uncoupled Python RK4...")
    # 7a. Compare 3D+3D interacting (V_ee=1) Ehrenfest acc_z(t) against central second difference
    # d^2<z1+z2>/dt^2 across both radial refinement (dr = 0.18, 0.09, 0.06 at lmax=2, Lmax=3)
    # and angular refinement (lmax = 1, 2, 3 at dr = 0.06, Nr = 90; max 28 * 90^2 = 2.27e5 << 1.2e6),
    # confirming convergence of discrete origin & angular-boundary commutators to continuum Ehrenfest!
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        dt = 0.004
        ehr_3d_drs = [0.18, 0.09, 0.06]
        ehr_3d_dr_errs = []
        for dr_e in ehr_3d_drs:
            Nr_e = int(round(5.4 / dr_e))
            csv_3d = tmp_p / f"ehr_3d_dr_{dr_e:.2f}.csv"
            run_oom_safe_cpp(
                [
                    str(BIN_2E), "--Nr", str(Nr_e), "--dr", str(dr_e), "--Z", "2.0", "--S", "0",
                    "--lmax", "2", "--Lmax", "3", "--imag-width", "0.0",
                    "--pulse", "sin2", "--omega", "0.25", "--E0", "0.04", "--cycles", "1",
                    "--dt", str(dt), "--steps", "400",
                    "--imag-steps", "1200", "--imag-dt", "0.003",
                    "--sample-every", "1", "--ent-every", "0",
                    "--threads", str(SIM_THREADS), "--trace-csv", str(csv_3d),
                ],
                f"suite7_ehrenfest_3d_dr{dr_e}",
            )
            tr3 = load_trace_csv(csv_3d)
            d2z_dt2_3d = (tr3["dip_z"][2:] - 2.0 * tr3["dip_z"][1:-1] + tr3["dip_z"][:-2]) / (dt * dt)
            acc_mid_3d = tr3["acc_z"][1:-1]
            ehr_3d_dr_errs.append(float(
                np.linalg.norm(d2z_dt2_3d - acc_mid_3d) / np.linalg.norm(acc_mid_3d)
            ))

        ehr_3d_lmaxs = [1, 2, 3]
        ehr_3d_lmax_errs = []
        for lm_e in ehr_3d_lmaxs:
            if lm_e == 2:
                ehr_3d_lmax_errs.append(ehr_3d_dr_errs[-1])
                continue
            csv_lm = tmp_p / f"ehr_3d_lm_{lm_e}.csv"
            run_oom_safe_cpp(
                [
                    str(BIN_2E), "--Nr", "90", "--dr", "0.06", "--Z", "2.0", "--S", "0",
                    "--lmax", str(lm_e), "--Lmax", str(lm_e + 1), "--imag-width", "0.0",
                    "--pulse", "sin2", "--omega", "0.25", "--E0", "0.04", "--cycles", "1",
                    "--dt", str(dt), "--steps", "400",
                    "--imag-steps", "1200", "--imag-dt", "0.003",
                    "--sample-every", "1", "--ent-every", "0",
                    "--threads", str(SIM_THREADS), "--trace-csv", str(csv_lm),
                ],
                f"suite7_ehrenfest_3d_lmax{lm_e}",
            )
            tr_l = load_trace_csv(csv_lm)
            d2z_l = (tr_l["dip_z"][2:] - 2.0 * tr_l["dip_z"][1:-1] + tr_l["dip_z"][:-2]) / (dt * dt)
            acc_l = tr_l["acc_z"][1:-1]
            ehr_3d_lmax_errs.append(float(
                np.linalg.norm(d2z_l - acc_l) / np.linalg.norm(acc_l)
            ))

        assert ehr_3d_dr_errs[0] > ehr_3d_dr_errs[1] > ehr_3d_dr_errs[2], (
            f"Non-monotonic dr Ehrenfest convergence: {ehr_3d_dr_errs}"
        )
        assert ehr_3d_lmax_errs[0] > ehr_3d_lmax_errs[1] > ehr_3d_lmax_errs[2], (
            f"Non-monotonic lmax Ehrenfest convergence: {ehr_3d_lmax_errs}"
        )
        assert ehr_3d_lmax_errs[-1] < 1e-3, (
            f"3D Ehrenfest at dr=0.06, lmax=3 exceeded 1e-3: {ehr_3d_lmax_errs[-1]}"
        )

        # 7b. Same Ehrenfest check in 1D+1D soft-core helium (smooth soft-core potential -> < 1e-3!)
        csv_1d = tmp_p / "ehr_1d.csv"
        run_oom_safe_cpp(
            [
                str(BIN_1D), "--Nx", "241", "--dx", "0.20", "--Z", "2.0",
                "--a2", "0.50", "--b2", "0.328", "--imag-width", "0.0",
                "--pulse", "sin2", "--omega", "0.18", "--E0", "0.06", "--cycles", "2",
                "--dt", str(dt), "--steps", "1200",
                "--imag-steps", "1000", "--imag-dt", "0.02",
                "--sample-every", "1", "--ent-every", "0",
                "--threads", str(SIM_THREADS), "--trace-csv", str(csv_1d),
            ],
            "suite7_ehrenfest_1d",
        )
        tr1 = load_trace_csv(csv_1d)
        d2x_dt2_1d = (tr1["dip"][2:] - 2.0 * tr1["dip"][1:-1] + tr1["dip"][:-2]) / (dt * dt)
        acc_mid_1d = tr1["acc"][1:-1]
        rel_ehr_1d = float(
            np.linalg.norm(d2x_dt2_1d - acc_mid_1d) / np.linalg.norm(acc_mid_1d)
        )
        assert rel_ehr_1d < 5e-4, f"1D Ehrenfest vs d^2<x>/dt^2 mismatch: {rel_ehr_1d}"

        # 7c. Independent uncoupled |l1 m1>|l2 m2> Python Lanczos + RK4 vs C++ qprop2e (V_ee = 1)
        Nr_rk, dr_rk, lmax_rk = 10, 0.40, 2
        omega_rk, E0_rk, n_cyc_rk, cep_rk = 0.45, 0.40, 1.5, 0.20
        dt_cpp_rk, dt_py_rk, t_tot_rk = 0.002, 0.0005, 1.2
        states = [(l, m) for l in range(lmax_rk + 1) for m in range(-l, l + 1)]
        n_ang = len(states)
        n_th, n_ph = 24, 48
        mu, w_mu = np.polynomial.legendre.leggauss(n_th)
        TH, PH = np.meshgrid(np.arccos(mu), np.linspace(0.0, 2.0 * np.pi, n_ph, endpoint=False), indexing="ij")
        W = np.outer(w_mu, np.full(n_ph, 2.0 * np.pi / n_ph))
        Y = np.array([sph_harm_y(l, m, TH, PH) for (l, m) in states])
        Z_hat = np.einsum("aij,ij,bij,ij->ab", Y.conj(), np.cos(TH), Y, W)
        pairs = [(a, b) for a, (_, m1) in enumerate(states) for b, (_, m2) in enumerate(states) if m1 + m2 == 0]
        n_pairs = len(pairs)
        Pk_list = []
        for k in range(2 * lmax_rk + 1):
            pref = 4.0 * np.pi / (2 * k + 1)
            Mqs = [np.einsum("aij,ij,bij,ij->ab", Y.conj(), sph_harm_y(k, q, TH, PH), Y, W) for q in range(-k, k + 1)]
            Pk = np.zeros((n_pairs, n_pairs), dtype=np.complex128)
            for pi, (a, c) in enumerate(pairs):
                for qi, (b, d) in enumerate(pairs):
                    Pk[pi, qi] = pref * sum(Mq[b, a].conj() * Mq[c, d] for Mq in Mqs)
            Pk_list.append(Pk)

        r_g = (np.arange(Nr_rk) + 1.0) * dr_rk
        inv_h2 = 1.0 / (dr_rk * dr_rk)
        N1 = n_ang * Nr_rk
        H1 = np.zeros((N1, N1), dtype=np.complex128)
        for idx_s, (l, _) in enumerate(states):
            D2 = np.diag(np.full(Nr_rk, -2.0 * inv_h2)) + np.diag(np.full(Nr_rk - 1, inv_h2), 1) + np.diag(np.full(Nr_rk - 1, inv_h2), -1)
            if l == 0:
                Zh = 2.0 * dr_rk
                D2[0, 0] = -2.0 * inv_h2 * (1.0 - Zh / (12.0 - 10.0 * Zh))
            M2 = -2.0 * (np.eye(Nr_rk) + (dr_rk * dr_rk / 12.0) * D2)
            sl = slice(idx_s * Nr_rk, (idx_s + 1) * Nr_rk)
            H1[sl, sl] = np.linalg.solve(M2, D2) + np.diag(-2.0 / r_g + 0.5 * l * (l + 1.0) / (r_g * r_g))
        DipZ = np.kron(Z_hat, np.diag(r_g))
        AccZ = np.kron(Z_hat, np.diag(-2.0 / (r_g * r_g)))
        H1_T, DipZ_T = H1.T.copy(), DipZ.T.copy()
        r_min, r_max = np.minimum.outer(r_g, r_g), np.maximum.outer(r_g, r_g)
        rad_ks = [(r_min ** k) / (r_max ** (k + 1)) for k in range(len(Pk_list))]
        pa_idx = np.array([p[0] for p in pairs])
        pb_idx = np.array([p[1] for p in pairs])

        def unpack_m(pa):
            pm = np.zeros((n_ang, Nr_rk, n_ang, Nr_rk), dtype=np.complex128)
            pm[pa_idx, :, pb_idx, :] = pa
            return pm.reshape(N1, N1)

        def pack_m(pm):
            return pm.reshape(n_ang, Nr_rk, n_ang, Nr_rk)[pa_idx, :, pb_idx, :]

        def apply_H(pa, ez_v):
            pm = unpack_m(pa)
            om = H1 @ pm + pm @ H1_T + (ez_v * (DipZ @ pm + pm @ DipZ_T) if ez_v != 0.0 else 0.0)
            op = pack_m(om)
            p2d = pa.reshape(n_pairs, Nr_rk * Nr_rk)
            vacc = sum((Pk @ p2d) * rk.ravel()[None, :] for Pk, rk in zip(Pk_list, rad_ks))
            return op + vacc.reshape(n_pairs, Nr_rk, Nr_rk)

        def ez_rk(t_val):
            Tp_rk = n_cyc_rk * (2.0 * math.pi / omega_rk)
            if t_val < 0.0 or t_val > Tp_rk:
                return 0.0
            return E0_rk * (math.sin(math.pi * t_val / Tp_rk) ** 2) * math.cos(omega_rk * t_val + cep_rk)

        check_mem_available_kb()
        dim_m0 = n_pairs * Nr_rk * Nr_rk
        evals, evecs = eigsh(
            LinearOperator((dim_m0, dim_m0), matvec=lambda v: apply_H(v.reshape(n_pairs, Nr_rk, Nr_rk), 0.0).ravel(), dtype=np.complex128),
            k=1, which="SA", tol=1e-14,
        )
        E0_py = float(np.real(evals[0]))
        pm0 = unpack_m(evecs[:, 0].astype(np.complex128).reshape(n_pairs, Nr_rk, Nr_rk))
        pm0 = 0.5 * (pm0 + pm0.T)
        pm0 /= np.linalg.norm(pm0)
        p_arr = pack_m(pm0)

        steps_cpp = int(round(t_tot_rk / dt_cpp_rk))
        samp_ev = 50
        sub = int(round(dt_cpp_rk / dt_py_rk))
        py_dz, py_az = [], []
        for sc in range(steps_cpp + 1):
            t_cur = sc * dt_cpp_rk
            if sc % samp_ev == 0:
                pm = unpack_m(p_arr)
                py_dz.append(float(2.0 * np.real(np.vdot(pm, DipZ @ pm))))
                py_az.append(float(2.0 * np.real(np.vdot(pm, AccZ @ pm)) - 2.0 * ez_rk(t_cur)))
            if sc == steps_cpp:
                break
            for j in range(sub):
                tj = t_cur + j * dt_py_rk
                k1 = -1j * apply_H(p_arr, ez_rk(tj))
                k2 = -1j * apply_H(p_arr + 0.5 * dt_py_rk * k1, ez_rk(tj + 0.5 * dt_py_rk))
                k3 = -1j * apply_H(p_arr + 0.5 * dt_py_rk * k2, ez_rk(tj + 0.5 * dt_py_rk))
                k4 = -1j * apply_H(p_arr + dt_py_rk * k3, ez_rk(tj + dt_py_rk))
                p_arr = p_arr + (dt_py_rk / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        csv_rk = tmp_p / "cpp_rk.csv"
        cpp_rk = run_oom_safe_cpp(
            [
                str(BIN_2E), "--Nr", str(Nr_rk), "--dr", str(dr_rk), "--Z", "2.0", "--S", "0",
                "--lmax", str(lmax_rk), "--Lmax", str(2 * lmax_rk), "--Kmax", str(2 * lmax_rk),
                "--pulse", "sin2", "--omega", str(omega_rk), "--E0", str(E0_rk),
                "--cycles", str(n_cyc_rk), "--cep", str(cep_rk),
                "--dt", str(dt_cpp_rk), "--steps", str(steps_cpp),
                "--imag-steps", "5000", "--imag-dt", "0.002",
                "--sample-every", str(samp_ev), "--ent-every", "0",
                "--threads", str(SIM_THREADS), "--trace-csv", str(csv_rk),
            ],
            "suite7_cpp_vs_py_rk4",
        )
        tr_rk = load_trace_csv(csv_rk)
        dE0_rk = abs(cpp_rk["imag_final_energy"] - E0_py)
        rel_dz_rk = float(np.max(np.abs(tr_rk["dip_z"] - np.array(py_dz))) / np.max(np.abs(py_dz)))
        rel_az_rk = float(np.max(np.abs(tr_rk["acc_z"] - np.array(py_az))) / np.max(np.abs(py_az)))
        assert dE0_rk < 1e-8 and rel_dz_rk < 1e-4 and rel_az_rk < 1e-4

    return {
        "passed": True,
        "ehrenfest_vs_d2z_dt2_3d_drs_at_lmax2": ehr_3d_drs,
        "ehrenfest_vs_d2z_dt2_3d_rel_l2_by_dr": ehr_3d_dr_errs,
        "ehrenfest_vs_d2z_dt2_3d_lmaxs_at_dr006": ehr_3d_lmaxs,
        "ehrenfest_vs_d2z_dt2_3d_rel_l2_by_lmax": ehr_3d_lmax_errs,
        "ehrenfest_vs_d2x_dt2_1d_rel_l2": rel_ehr_1d,
        "indep_python_rk4_vs_cpp_dE0_au": dE0_rk,
        "indep_python_rk4_vs_cpp_rel_dip_z": rel_dz_rk,
        "indep_python_rk4_vs_cpp_rel_acc_z": rel_az_rk,
    }


# ============================================================================
# Suite 8: 1D+1D Soft-Core O(dt^2) Convergence, SAE Calibration & V_ee=0 Separability
# ============================================================================
def suite_8_1d1d_convergence_and_controls() -> Dict[str, Any]:
    print("[Suite 8] 1D+1D soft-core O(dt^2) convergence, screened SAE & V_ee=0 separability (Nx=401 <= 641)...")
    Nx, dx = 401, 0.25
    T_phys = 12.0
    sample_dt = 0.20

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)

        def run_1d(dt: float, vee_sc: float = 1.0, sae: bool = False) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
            steps = int(round(T_phys / dt))
            samp_ev = int(round(sample_dt / dt))
            csv_p = tmp_p / f"tr1d_dt{dt:.4f}_v{vee_sc}_s{int(sae)}.csv"
            cmd = [
                str(BIN_1D), "--Nx", str(Nx), "--dx", str(dx), "--Z", "2.0",
                "--a2", "0.50", "--b2", "0.328",
                "--imag-width", "16.0", "--imag-vmax", "4.0", "--imag-order", "4",
                "--pulse", "sin2", "--omega", str(OMEGA_400), "--E0", "0.12", "--cycles", "2",
                "--dt", str(dt), "--steps", str(steps),
                "--imag-steps", "900", "--imag-dt", "0.04",
                "--sample-every", str(samp_ev), "--ent-every", "5",
                "--threads", str(SIM_THREADS), "--trace-csv", str(csv_p),
            ]
            if sae:
                cmd.extend(["--sae-screened", "--sae-target-ip", "0.90362834"])
            else:
                cmd.extend(["--vee-scale", str(vee_sc)])
            out = run_oom_safe_cpp(cmd, f"suite8_1d_dt{dt}_v{vee_sc}_s{int(sae)}")
            return out, load_trace_csv(csv_p)

        r_ref, tr_ref = run_1d(0.0025)
        dts_1d = [0.04, 0.02, 0.01]
        err_acc = []
        accs_by_dt = {}
        for dt in dts_1d:
            _, tr_dt = run_1d(dt)
            accs_by_dt[dt] = tr_dt["acc"]
            err_acc.append(float(np.max(np.abs(tr_dt["acc"] - tr_ref["acc"]))))
        # Successive Richardson differences ||a(0.04)-a(0.02)|| / ||a(0.02)-a(0.01)|| (exact, zero ref bias)
        rich_d1 = float(np.max(np.abs(accs_by_dt[0.04] - accs_by_dt[0.02])))
        rich_d2 = float(np.max(np.abs(accs_by_dt[0.02] - accs_by_dt[0.01])))
        slope_1d_rich = math.log2(rich_d1 / rich_d2)
        slope_1d_vs_ref = math.log2(err_acc[1] / err_acc[2])
        assert 1.92 <= slope_1d_rich <= 2.08, f"1D+1D Richardson Strang slope != 2: {slope_1d_rich}"
        assert abs(r_ref["imag_final_energy"] - (-2.9035913)) < 2e-5

        r_sae, _ = run_1d(0.04, sae=True)
        assert abs(r_sae["imag_final_energy"] - (-0.90362834)) < 1e-6

        r_v0, tr_v0 = run_1d(0.04, vee_sc=0.0)
        slin_v0 = tr_v0["s_lin"][tr_v0["s_lin"] >= 0.0]
        max_slin_v0 = float(np.max(slin_v0))
        assert max_slin_v0 < 1e-13, f"V_ee=0 must remain separable: max S_lin={max_slin_v0}"

    return {
        "passed": True,
        "Nx": Nx,
        "he_1d1d_gs_energy_au": r_ref["imag_final_energy"],
        "sae_1d_gs_energy_au": r_sae["imag_final_energy"],
        "sae_1d_calibrated_sigma_au": r_sae["sae_sigma"],
        "dt_values": dts_1d,
        "dt_ref": 0.0025,
        "max_err_acc_vs_ref": err_acc,
        "richardson_order_004_002_001": slope_1d_rich,
        "order_vs_ref_002_to_001": slope_1d_vs_ref,
        "vee0_max_s_lin": max_slin_v0,
    }


# ============================================================================
# Suite 9: Hann^2 (sin^4) FFT, DC-Subtraction Invariance & Gabor Uncertainty
# ============================================================================
def suite_9_hann2_and_gabor_transforms() -> Dict[str, Any]:
    print("[Suite 9] Hann^2 (sin^4) window identity, zero-area pulse, DC invariance & Gabor uncertainty...")
    # 9a. Exact identity np.hanning(M)**2 == sin^4(pi * t / Tp)
    M = 4413
    Tp = 8.0 * T0_400
    t = np.linspace(0.0, Tp, M)
    w_np = np.hanning(M) ** 2
    w_sin4 = np.sin(np.pi * t / Tp) ** 4
    win_diff = float(np.max(np.abs(w_np - w_sin4)))
    assert win_diff < 1e-15

    # 9b. Zero net electric-field area & A_z(Tp) == 0 for 8-cycle sin^2 pulse
    ez = 0.20 * (np.sin(np.pi * t / Tp) ** 2) * np.cos(OMEGA_400 * t)
    pulse_area = float(abs(np.trapezoid(ez, t)))
    assert pulse_area < 1e-15

    # 9c. DC-mean subtraction invariance on production 3D trace for hbar*Omega >= 10 eV
    prod_csv = ROOT / "results" / "lineshine_real" / "step3_3dhe_highI" / "he3d_52ch_I150_full.csv"
    d_prod = load_trace_csv(prod_csv)
    t_p, acc_p = d_prod["t"], d_prod["acc_z"]
    if len(t_p) > 3 and (t_p[-1] - t_p[-2]) < 0.9 * (t_p[1] - t_p[0]):
        t_p, acc_p = t_p[:-1], acc_p[:-1]
    dt_p = float(t_p[1] - t_p[0])
    w_p = np.hanning(len(acc_p)) ** 2
    nfft = 1 << (len(acc_p) * 4 - 1).bit_length()
    ev_p = 2.0 * math.pi * np.fft.rfftfreq(nfft, d=dt_p) * EV_PER_AU
    sp_dc = np.abs(np.fft.rfft((acc_p - float(np.mean(acc_p))) * w_p, n=nfft)) ** 2
    sp_raw = np.abs(np.fft.rfft(acc_p * w_p, n=nfft)) ** 2
    Up15 = ((0.206741 ** 2) / (4.0 * OMEGA_400 ** 2)) * EV_PER_AU
    m_ser = (ev_p >= 10.0) & (ev_p <= IP1_EV + 3.17 * Up15)
    pn_dc = sp_dc / float(np.max(sp_dc[m_ser]))
    pn_raw = sp_raw / float(np.max(sp_raw[m_ser]))
    m_phys = (ev_p >= 10.0) & (ev_p <= 320.0)
    max_dc_rel_diff = float(np.max(np.abs(pn_dc[m_phys] - pn_raw[m_phys]) / np.maximum(pn_dc[m_phys], 1e-18)))
    assert max_dc_rel_diff < 1e-6

    # 9d. Gabor Gaussian window Heisenberg minimum uncertainty product Delta_t * Delta_Omega == 1/2
    sigma_t = 1.0 / (3.0 * OMEGA_400)
    tg = np.linspace(-10.0 * sigma_t, 10.0 * sigma_t, 4096)
    dt_g = float(tg[1] - tg[0])
    g = np.exp(-0.5 * (tg / sigma_t) ** 2)
    p_t = g * g
    p_t /= np.trapezoid(p_t, tg)
    delta_t = math.sqrt(float(np.trapezoid((tg ** 2) * p_t, tg)))
    G_w = np.fft.fftshift(np.fft.fft(g)) * dt_g
    wg = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(len(tg), d=dt_g))
    p_w = np.abs(G_w) ** 2
    p_w /= np.trapezoid(p_w, wg)
    delta_w = math.sqrt(float(np.trapezoid((wg ** 2) * p_w, wg)))
    uncertainty_prod = delta_t * delta_w
    assert abs(uncertainty_prod - 0.5) < 1e-12

    return {
        "passed": True,
        "hann2_vs_sin4_max_abs_diff": win_diff,
        "eight_cycle_sin2_pulse_net_area": pulse_area,
        "dc_subtraction_max_rel_diff_10_to_320eV": max_dc_rel_diff,
        "gabor_sigma_t_au": sigma_t,
        "gabor_sigma_t_over_T0": sigma_t / T0_400,
        "gabor_heisenberg_uncertainty_product": uncertainty_prod,
    }


# ============================================================================
# Suite 10: Complex 2e-SFA Saddle-Point Jacobian (3x3 vs 5x5 Hessian) & alpha_I
# ============================================================================
def suite_10_2e_sfa_caustics_and_alpha_I() -> Dict[str, Any]:
    print("[Suite 10] Complex 2e-SFA 3x3 Jacobian vs 5x5 Schur Hessian & finite-difference alpha_I...")

    def solve_caustic_and_check_5x5(E0: float, family: str) -> Dict[str, float]:
        Up_au = (E0 ** 2) / (4.0 * OMEGA_400 ** 2)
        Up_ev = Up_au * EV_PER_AU
        r1, r2 = IP1_EV / Up_ev, IP2_EV / Up_ev
        guesses = {
            "1+1": (0.35 + 0.50j, 0.28 + 0.80j, 4.35 + 0.0j),
            "1+2": (-math.pi + 0.35 + 0.50j, 0.28 + 0.80j, 4.35 + 0.0j),
            "1+3": (-2.0 * math.pi + 0.35 + 0.50j, 0.28 + 0.80j, 4.35 + 0.0j),
        }

        def k_st(a, b):
            return -(np.cos(b) - np.cos(a)) / (b - a)

        def f1(a1, ar):
            return 2.0 * (k_st(a1, ar) - np.sin(a1)) ** 2 + r1

        def f2(a2, ar):
            return 2.0 * (k_st(a2, ar) - np.sin(a2)) ** 2 + r2

        def om_sp(a1, a2, ar):
            return 2.0 * (k_st(a1, ar) - np.sin(ar)) ** 2 + 2.0 * (k_st(a2, ar) - np.sin(ar)) ** 2 + r1 + r2

        def det_3x3(a1, a2, ar):
            eps = 1e-6
            M = np.zeros((3, 3), dtype=np.complex128)
            M[0, 0] = (f1(a1 + eps, ar) - f1(a1 - eps, ar)) / (2.0 * eps)
            M[0, 2] = (f1(a1, ar + eps) - f1(a1, ar - eps)) / (2.0 * eps)
            M[1, 1] = (f2(a2 + eps, ar) - f2(a2 - eps, ar)) / (2.0 * eps)
            M[1, 2] = (f2(a2, ar + eps) - f2(a2, ar - eps)) / (2.0 * eps)
            M[2, 0] = (om_sp(a1 + eps, a2, ar) - om_sp(a1 - eps, a2, ar)) / (2.0 * eps)
            M[2, 1] = (om_sp(a1, a2 + eps, ar) - om_sp(a1, a2 - eps, ar)) / (2.0 * eps)
            M[2, 2] = (om_sp(a1, a2, ar + eps) - om_sp(a1, a2, ar - eps)) / (2.0 * eps)
            return np.linalg.det(M)

        def res(z):
            return np.array([f1(z[0], z[2]), f2(z[1], z[2]), det_3x3(z[0], z[1], z[2])], dtype=np.complex128)

        z = np.array(guesses[family], dtype=np.complex128)
        for _ in range(40):
            fv = res(z)
            if np.max(np.abs(fv)) < 1e-12:
                break
            J = np.zeros((3, 3), dtype=np.complex128)
            for j in range(3):
                dz = np.zeros(3, dtype=np.complex128)
                dz[j] = 1e-6
                J[:, j] = (res(z + dz) - res(z - dz)) / 2e-6
            z -= np.linalg.solve(J, fv)

        a1, a2, ar = z
        if family in ("1+2", "1+3"):
            assert float(np.real(a1)) < float(np.real(a2)) < float(np.real(ar)), (
                f"Causal Dyson time-ordering violated for {family}: Re(z)={np.real(z)}"
            )
        om_c_up = om_sp(a1, a2, ar)
        om_c_au = om_c_up * Up_au

        # Independently build the EXACT analytical 5D gradient & 5x5 full action Hessian of
        # Phi(p1, p2, t1, t2, tr) = Omega*tr - \sum_j \int_{tj}^{tr} [1/2 (pj + Az(t))^2 + Ip_j] dt
        t1, t2, tr = a1 / OMEGA_400, a2 / OMEGA_400, ar / OMEGA_400
        p1 = 2.0 * math.sqrt(Up_au) * k_st(a1, ar)
        p2 = 2.0 * math.sqrt(Up_au) * k_st(a2, ar)
        ip1_au, ip2_au = IP1_EV / EV_PER_AU, IP2_EV / EV_PER_AU
        A0 = E0 / OMEGA_400
        w = OMEGA_400

        def A_of(tt):
            return -A0 * np.sin(w * tt)

        def Ez_of(tt):
            return E0 * np.cos(w * tt)

        def int_disp(p, ta, tb):
            return p * (tb - ta) + (A0 / w) * (np.cos(w * tb) - np.cos(w * ta))

        v1_b, v1_r = p1 + A_of(t1), p1 + A_of(tr)
        v2_b, v2_r = p2 + A_of(t2), p2 + A_of(tr)
        grad_5d = np.array([
            -int_disp(p1, t1, tr),
            -int_disp(p2, t2, tr),
            0.5 * v1_b * v1_b + ip1_au,
            0.5 * v2_b * v2_b + ip2_au,
            om_c_au - (0.5 * v1_r * v1_r + ip1_au + 0.5 * v2_r * v2_r + ip2_au),
        ], dtype=np.complex128)

        H_5d = np.zeros((5, 5), dtype=np.complex128)
        # (p1, p2, t1, t2, tr) indices: 0, 1, 2, 3, 4
        H_5d[0, 0] = -(tr - t1)
        H_5d[1, 1] = -(tr - t2)
        H_5d[0, 2] = H_5d[2, 0] = +v1_b
        H_5d[0, 4] = H_5d[4, 0] = -v1_r
        H_5d[1, 3] = H_5d[3, 1] = +v2_b
        H_5d[1, 4] = H_5d[4, 1] = -v2_r
        H_5d[2, 2] = -v1_b * Ez_of(t1)
        H_5d[3, 3] = -v2_b * Ez_of(t2)
        H_5d[4, 4] = +(v1_r + v2_r) * Ez_of(tr)

        sv5 = np.linalg.svd(H_5d, compute_uv=False)
        rel_sigma_min_5x5 = float(sv5[-1] / sv5[0])
        max_grad_5d = float(np.max(np.abs(grad_5d)))
        assert max_grad_5d < 1e-12, f"5D stationary gradient nonzero: {max_grad_5d}"
        assert rel_sigma_min_5x5 < 1e-11, f"5x5 Hessian not singular at 3x3 caustic: {rel_sigma_min_5x5}"

        return {
            "caustic_re_eV": float(np.real(om_c_up) * Up_ev),
            "caustic_im_eV": float(np.imag(om_c_up) * Up_ev),
            "grad_5d_max_abs": max_grad_5d,
            "hessian_5x5_sigma_min_over_max": rel_sigma_min_5x5,
        }

    caustics = {}
    for tag_i, E0_i in (("I0.90", 0.160000), ("I1.50", 0.206741), ("I2.00", 0.238724)):
        caustics[tag_i] = {
            fam: solve_caustic_and_check_5x5(E0_i, fam) for fam in ("1+2", "1+3", "1+1")
        }

    # Verify dipole-phase slope alpha_I = -d(Re Phi)/dI via direct centered finite difference in I!
    def solve_phi_and_analytic_alpha(I_wcm2: float, om_ev: float, guess: Tuple[complex, complex, complex]):
        E0 = math.sqrt(I_wcm2 / I_AU_WCM2)
        Up_au = (E0 ** 2) / (4.0 * OMEGA_400 ** 2)
        Up_ev = Up_au * EV_PER_AU
        r1, r2 = IP1_EV / Up_ev, IP2_EV / Up_ev
        om_up = om_ev / Up_ev

        def k_st(a, b):
            return -(np.cos(b) - np.cos(a)) / (b - a)

        def F(z):
            a1, a2, ar = z
            k1, k2 = k_st(a1, ar), k_st(a2, ar)
            return np.array([
                2.0 * (k1 - np.sin(a1)) ** 2 + r1,
                2.0 * (k2 - np.sin(a2)) ** 2 + r2,
                2.0 * (k1 - np.sin(ar)) ** 2 + 2.0 * (k2 - np.sin(ar)) ** 2 + r1 + r2 - om_up,
            ], dtype=np.complex128)

        z = np.array(guess, dtype=np.complex128)
        for _ in range(40):
            fv = F(z)
            if np.max(np.abs(fv)) < 1e-13:
                break
            J = np.zeros((3, 3), dtype=np.complex128)
            for j in range(3):
                dz = np.zeros(3, dtype=np.complex128)
                dz[j] = 1e-7
                J[:, j] = (F(z + dz) - F(z - dz)) / 2e-7
            z -= np.linalg.solve(J, fv)

        a1, a2, ar = z

        def int_kin(a, b):
            k = k_st(a, b)
            return (2.0 * k * k + 1.0) * (b - a) + 4.0 * k * (np.cos(b) - np.cos(a)) - 0.5 * (np.sin(2.0 * b) - np.sin(2.0 * a))

        # Exact saddle-point phase Phi = Omega*tr - S_Volkov (in radians, atomic units)
        S_volkov = (Up_au / OMEGA_400) * (
            int_kin(a1, ar) + r1 * (ar - a1) + int_kin(a2, ar) + r2 * (ar - a2)
        )
        Phi = (om_ev / EV_PER_AU) * (ar / OMEGA_400) - S_volkov

        dS_dUp = (int_kin(a1, ar) + int_kin(a2, ar)) / OMEGA_400
        dUp_dI = 1.0 / (4.0 * OMEGA_400 * OMEGA_400 * I_AU_WCM2)
        alpha_ana_1e13 = float(np.real(dS_dUp) * dUp_dI * 1e13)
        return Phi, alpha_ana_1e13, tuple(z)

    alpha_checks = []
    I0_w = (0.238724 ** 2) * I_AU_WCM2
    dI_w = 1.0e11  # 0.005% perturbation for high-accuracy centered finite difference
    for lbl, om_ev, g0 in [
        ("1+1_245eV", 244.8, (0.45 + 0.55j, 0.35 + 0.85j, 3.8 + 0.0j)),
        ("1+1_269eV", 268.7, (0.45 + 0.55j, 0.35 + 0.85j, 4.0 + 0.0j)),
        ("1+3_150eV", 150.0, (-2 * math.pi + 0.45 + 0.55j, 0.35 + 0.85j, 4.1 + 0.0j)),
        ("1+3_240eV", 240.0, (-2 * math.pi + 0.45 + 0.55j, 0.35 + 0.85j, 4.3 + 0.0j)),
    ]:
        Phi0, a_ana, z0 = solve_phi_and_analytic_alpha(I0_w, om_ev, g0)
        if lbl.startswith("1+3"):
            assert float(np.real(z0[0])) < float(np.real(z0[1])) < float(np.real(z0[2])), (
                f"Causal Dyson time-ordering violated for {lbl}: Re(z0)={np.real(z0)}"
            )
        Phi_p, _, _ = solve_phi_and_analytic_alpha(I0_w + dI_w, om_ev, z0)
        Phi_m, _, _ = solve_phi_and_analytic_alpha(I0_w - dI_w, om_ev, z0)
        # alpha_I = -d(Re Phi)/dI in units of 10^-13 cm^2/W
        a_fd = -float((np.real(Phi_p) - np.real(Phi_m)) / (2.0 * dI_w)) * 1e13
        rel_err = abs(a_ana - a_fd) / abs(a_ana)
        assert rel_err < 1e-8, f"alpha_I envelope-theorem vs FD mismatch ({lbl}): {rel_err}"
        alpha_checks.append({
            "case": lbl,
            "photon_energy_eV": om_ev,
            "alpha_I_analytic_1e13_cm2_per_W": a_ana,
            "alpha_I_finite_diff_1e13_cm2_per_W": a_fd,
            "rel_err_analytic_vs_fd": rel_err,
        })

    # Verify exact simultaneous classical return maxima (zero bin dilation) for CW and 8-cycle sin^2 pulse
    sys.path.insert(0, str(ROOT / "scripts"))
    from audit_layer2_raw_to_latex import solve_classical_cw_simultaneous, solve_classical_8cyc  # type: ignore
    cw_sim = solve_classical_cw_simultaneous()
    p8_sim = solve_classical_8cyc(0.238724, 8)
    assert abs(cw_sim["ser"] - 3.1731) < 5e-4 and abs(cw_sim["c12"] - 4.6780) < 5e-4
    assert abs(cw_sim["c13"] - 5.5292) < 5e-4 and abs(cw_sim["c11"] - 6.3463) < 5e-4
    assert abs(p8_sim["ser"] - 3.1694) < 1e-3 and abs(p8_sim["c12"] - 4.7401) < 2e-3
    assert abs(p8_sim["c13"] - 5.4056) < 2e-3 and abs(p8_sim["c11"] - 6.3388) < 2e-3

    return {
        "passed": True,
        "caustics_3x3_vs_5x5_schur_hessian": caustics,
        "dipole_phase_alpha_I_checks_at_I200": alpha_checks,
        "classical_simultaneous_cw_Up": cw_sim,
        "classical_simultaneous_8cyc_sin2_Up": p8_sim,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mem_start = check_mem_available_kb()

    s1 = suite_1_kato_cusp_multipole_and_dipole()
    s234 = suites_2_3_4_3d_propagation_accuracy()
    s56 = suites_5_6_vee_norm_cap_symmetry()
    s7 = suite_7_ehrenfest_and_independent_rk4()
    s8 = suite_8_1d1d_convergence_and_controls()
    s9 = suite_9_hann2_and_gabor_transforms()
    s10 = suite_10_2e_sfa_caustics_and_alpha_I()

    child_peak_rss_kb = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    self_peak_rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    mem_end = check_mem_available_kb()
    elapsed_s = time.perf_counter() - t0

    report = {
        "paper": "Paper I (APL Computational Physics) - Exact Full-Dimensional (3D+3D) Helium HHG & DER",
        "all_passed": True,
        "wall_time_sec": elapsed_s,
        "oom_safety": {
            "lock_file": LOCK_FILE,
            "address_space_cap_bytes": AS_LIMIT_BYTES,
            "omp_threads": SIM_THREADS,
            "mem_available_start_kb": mem_start,
            "mem_available_end_kb": mem_end,
            "max_child_rss_kb": child_peak_rss_kb,
            "max_python_rss_kb": self_peak_rss_kb,
        },
        "suite_1_kato_cusp_multipole_and_dipole": s1,
        **s234,
        **s56,
        "suite_7_ehrenfest_and_independent_rk4": s7,
        "suite_8_1d1d_convergence_and_controls": s8,
        "suite_9_hann2_and_gabor_transforms": s9,
        "suite_10_2e_sfa_caustics_and_alpha_I": s10,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n=== ALL 10 PAPER I NUMERICAL VERIFICATION SUITES PASSED in {elapsed_s:.2f}s ===\n"
        f"Peak child RSS = {child_peak_rss_kb / 1024.0:.1f} MiB | "
        f"Peak Python RSS = {self_peak_rss_kb / 1024.0:.1f} MiB | "
        f"Saved -> {REPORT_PATH}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
