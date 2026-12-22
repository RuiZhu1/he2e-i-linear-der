#!/usr/bin/env python3
"""
Layer 1 Zero-Trust Independent 3D+3D Length-Gauge Verification Solver (P1 & P3)
================================================================================
Completely independent second-algorithm reference implementation in pure
Python/NumPy/SciPy to cross-check the production C++ HPC solver (bin/qprop2e)
used in BOTH Paper 1 (APL CP, 3D+3D linear HHG/DER) and Paper 3 (PRL, 3D+3D
linear entanglement intensity ladder + exact static He Schmidt decomposition)
in the FULL interacting regime (V_ee = 1, strong z-polarized driving).

Independent differences from C++ (src/qprop2e_core.cpp):
  1. Uncoupled |l1 m1>|l2 m2> basis with m1 + m2 = 0 (NO coupled bipolar harmonics,
     NO Clebsch-Gordan / Wigner 3j-6j tables, NO natural-parity pre-filtering).
  2. Angular dipole <l'm|cos(theta)|lm> and multipole P_k(r1_hat . r2_hat) matrices:
     exact 2D Gauss-Legendre x Fourier quadrature of scipy.special.sph_harm_y on S^2.
  3. Ground state: exact Lanczos eigensolver (scipy.sparse.linalg.eigsh) to 1e-14
     (NO imaginary-time Strang relaxation).
  4. Time propagation: textbook 4th-order Runge-Kutta (RK4) on full uncoupled H(t)
     (NO Strang splitting, NO sparse Chebyshev dipole, NO low-mem V_ee Chebyshev,
     NO Thomas tridiagonal sweeps, NO exchange-symmetry single-transpose ADI).
  5. Entanglement S_vN(t), S_lin(t), & static Schmidt eigenvalues {lambda_k}:
     direct full-matrix SVD on the uncoupled (N1 x N1) wavefunction matrix.

Usage:
  /home/marcelo-group/miniconda3/envs/lcd/bin/python scripts/audit_layer1_independent_3d_lg.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import numpy as np
from scipy.special import sph_harm_y
from scipy.sparse.linalg import eigsh, LinearOperator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "bin", "qprop2e")


def build_angular_quadrature(lmax: int):
    states = [(l, m) for l in range(lmax + 1) for m in range(-l, l + 1)]
    n_ang = len(states)
    n_th = max(24, 4 * lmax + 8)
    n_ph = max(48, 8 * lmax + 8)
    mu, w_mu = np.polynomial.legendre.leggauss(n_th)
    th = np.arccos(mu)
    ph = np.linspace(0.0, 2.0 * np.pi, n_ph, endpoint=False)
    w_ph = 2.0 * np.pi / n_ph
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    W = np.outer(w_mu, np.full(n_ph, w_ph))

    Y = np.zeros((n_ang, n_th, n_ph), dtype=np.complex128)
    for idx, (l, m) in enumerate(states):
        Y[idx] = sph_harm_y(l, m, TH, PH)

    gram = np.einsum("aij,bij,ij->ab", Y.conj(), Y, W)
    assert np.max(np.abs(gram - np.eye(n_ang))) < 1e-14

    # z_hat = cos(theta)
    Z_hat = np.einsum("aij,ij,bij,ij->ab", Y.conj(), np.cos(TH), Y, W)
    assert np.max(np.abs(Z_hat - Z_hat.conj().T)) < 1e-14

    # Restrict two-electron angular basis strictly to M_L = m1 + m2 = 0 pairs
    pairs = [(a, b) for a, (l1, m1) in enumerate(states)
             for b, (l2, m2) in enumerate(states) if m1 + m2 == 0]
    n_pairs = len(pairs)

    # Full Pk matrices projected directly onto M_L = 0 uncoupled pairs
    Pk_list = []
    for k in range(2 * lmax + 1):
        pref = 4.0 * np.pi / (2 * k + 1)
        Mq_list = []
        for q in range(-k, k + 1):
            Ykq = sph_harm_y(k, q, TH, PH)
            Mq = np.einsum("aij,ij,bij,ij->ab", Y.conj(), Ykq, Y, W)
            Mq_list.append(Mq)
        Pk = np.zeros((n_pairs, n_pairs), dtype=np.complex128)
        for p_idx, (a, c) in enumerate(pairs):
            for q_idx, (b, d) in enumerate(pairs):
                val = 0.0j
                for Mq in Mq_list:
                    val += Mq[b, a].conj() * Mq[c, d]
                Pk[p_idx, q_idx] = pref * val
        assert np.max(np.abs(Pk - Pk.conj().T)) < 1e-13
        Pk_list.append(Pk)

    return states, pairs, Z_hat, Pk_list


def build_radial_ops(Nr: int, dr: float, Z: float):
    r = (np.arange(Nr) + 1.0) * dr
    inv_h2 = 1.0 / (dr * dr)

    def make_T_rad(l: int):
        D2 = np.zeros((Nr, Nr))
        M2 = np.zeros((Nr, Nr))
        for i in range(Nr):
            D2[i, i] = -2.0 * inv_h2
            M2[i, i] = -10.0 / 6.0
            if i > 0:
                D2[i, i - 1] = inv_h2
                M2[i, i - 1] = -1.0 / 6.0
            if i + 1 < Nr:
                D2[i, i + 1] = inv_h2
                M2[i, i + 1] = -1.0 / 6.0
        if l == 0 and Z > 0.0:
            Zh = Z * dr
            D2[0, 0] = -2.0 * inv_h2 * (1.0 - Zh / (12.0 - 10.0 * Zh))
            M2[0, 0] = -2.0 * (1.0 + (dr * dr / 12.0) * D2[0, 0])
        return np.linalg.solve(M2, D2)

    return r, make_T_rad


def eval_ez(t: float, E0: float, omega: float, n_cycles: float, cep: float = 0.0) -> float:
    Tp = n_cycles * (2.0 * math.pi / omega)
    if t < 0.0 or t > Tp:
        return 0.0
    s = math.sin(math.pi * t / Tp)
    return E0 * (s * s) * math.cos(omega * t + cep)


def run_independent_3d_lg_vs_cpp(lmax: int, Nr: int = 10, dr: float = 0.40, Z: float = 2.0,
                                 omega: float = 0.45, E0: float = 0.40, n_cycles: float = 1.5,
                                 dt_cpp: float = 0.002, dt_rk4: float = 0.0005, t_total: float = 1.6,
                                 cep: float = 0.20, vee_scale: float = 1.0):
    t0 = time.time()
    states, pairs, Z_hat, Pk_list = build_angular_quadrature(lmax)
    n_ang = len(states)
    n_pairs = len(pairs)
    N1 = n_ang * Nr
    dim_m0 = n_pairs * Nr * Nr
    print(f"\n=== [Independent Uncoupled 3D+3D LG RK4 vs C++ qprop2e] lmax={lmax}, Lmax={2*lmax} (k=0..{2*lmax}), Nr={Nr}, dim(M=0)={dim_m0}, V_ee={vee_scale}, E0={E0} ===")

    r, make_T_rad = build_radial_ops(Nr, dr, Z)
    H1 = np.zeros((N1, N1), dtype=np.complex128)
    for a, (l, m) in enumerate(states):
        sl = slice(a * Nr, (a + 1) * Nr)
        H1[sl, sl] = make_T_rad(l) + np.diag(-Z / r + 0.5 * l * (l + 1.0) / (r * r))
    DipZ = np.kron(Z_hat, np.diag(r))
    AccZ = np.kron(Z_hat, np.diag(-Z / (r * r)))
    H1_T, DipZ_T = H1.T.copy(), DipZ.T.copy()

    r_min, r_max = np.minimum.outer(r, r), np.maximum.outer(r, r)
    rad_ks = [vee_scale * (r_min ** k) / (r_max ** (k + 1)) for k in range(len(Pk_list))]

    # Map between compact M_L=0 pair array (n_pairs, Nr, Nr) and full (N1, N1) matrix
    pair_a = np.array([p[0] for p in pairs], dtype=int)
    pair_b = np.array([p[1] for p in pairs], dtype=int)

    def unpack_mat(p_arr):
        pm = np.zeros((n_ang, Nr, n_ang, Nr), dtype=np.complex128)
        pm[pair_a, :, pair_b, :] = p_arr
        return pm.reshape(N1, N1)

    def pack_arr(pm):
        p4 = pm.reshape(n_ang, Nr, n_ang, Nr)
        return p4[pair_a, :, pair_b, :]

    def apply_H_pairs(p_arr, ez_v):
        pm = unpack_mat(p_arr)
        out_m = H1 @ pm + pm @ H1_T
        if ez_v != 0.0:
            out_m = out_m + ez_v * (DipZ @ pm + pm @ DipZ_T)
        out_p = pack_arr(out_m)
        if vee_scale != 0.0:
            p2d = p_arr.reshape(n_pairs, Nr * Nr)
            v_acc = np.zeros_like(p2d)
            for Pk, rk in zip(Pk_list, rad_ks):
                v_acc += (Pk @ p2d) * rk.ravel()[None, :]
            out_p = out_p + v_acc.reshape(n_pairs, Nr, Nr)
        return out_p

    # Exact ground state via Lanczos on full uncoupled M_L=0 H0
    H0_op = LinearOperator((dim_m0, dim_m0),
                           matvec=lambda v: apply_H_pairs(v.reshape(n_pairs, Nr, Nr), 0.0).ravel(),
                           dtype=np.complex128)
    evals, evecs = eigsh(H0_op, k=1, which="SA", tol=1e-14)
    E0_ref = float(np.real(evals[0]))
    pm0 = unpack_mat(evecs[:, 0].astype(np.complex128).reshape(n_pairs, Nr, Nr))
    pm0 = 0.5 * (pm0 + pm0.T)
    pm0 /= np.linalg.norm(pm0)
    p_arr = pack_arr(pm0)

    def measure_py(pa, ez_v):
        pm = unpack_mat(pa)
        dz = float(2.0 * np.real(np.vdot(pm, DipZ @ pm)))
        az = float(2.0 * np.real(np.vdot(pm, AccZ @ pm)) - 2.0 * ez_v)
        sv = np.linalg.svd(pm, compute_uv=False)
        lam = (sv * sv) / np.sum(sv * sv)
        lam_pos = lam[lam > 1e-15]
        svn = float(-np.sum(lam_pos * np.log(lam_pos)))
        slin = float(1.0 - np.sum(lam * lam))
        return dz, az, svn, slin, np.sort(lam)[::-1]

    _, _, gs_svn_py, gs_slin_py, gs_schmidt_py = measure_py(p_arr, 0.0)

    steps_cpp = int(round(t_total / dt_cpp))
    sample_dt = 0.10
    sample_every_cpp = int(round(sample_dt / dt_cpp))
    sub = int(round(dt_cpp / dt_rk4))
    assert abs(sub * dt_rk4 - dt_cpp) < 1e-12

    py_trace = []
    for sc in range(steps_cpp + 1):
        t = sc * dt_cpp
        if sc % sample_every_cpp == 0:
            ez_t = eval_ez(t, E0, omega, n_cycles, cep)
            dz, az, svn, slin, _ = measure_py(p_arr, ez_t)
            py_trace.append((t, dz, az, svn, slin))
        if sc == steps_cpp:
            break
        for j in range(sub):
            tj = t + j * dt_rk4
            ez0 = eval_ez(tj, E0, omega, n_cycles, cep)
            ezm = eval_ez(tj + 0.5 * dt_rk4, E0, omega, n_cycles, cep)
            ez1 = eval_ez(tj + dt_rk4, E0, omega, n_cycles, cep)
            k1 = -1j * apply_H_pairs(p_arr, ez0)
            k2 = -1j * apply_H_pairs(p_arr + 0.5 * dt_rk4 * k1, ezm)
            k3 = -1j * apply_H_pairs(p_arr + 0.5 * dt_rk4 * k2, ezm)
            k4 = -1j * apply_H_pairs(p_arr + dt_rk4 * k3, ez1)
            p_arr = p_arr + (dt_rk4 / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    norm_drift = abs(np.linalg.norm(p_arr) ** 2 - 1.0)
    print(f"  Indep. Python RK4 done in {time.time()-t0:.2f}s | norm_drift={norm_drift:.2e}")

    with tempfile.TemporaryDirectory() as tmp:
        csv_cpp = os.path.join(tmp, "cpp.csv")
        sch_cpp = os.path.join(tmp, "sch.csv")
        cmd = [
            BIN,
            "--Nr", str(Nr), "--dr", str(dr), "--Z", str(Z), "--S", "0",
            "--lmax", str(lmax), "--Lmax", str(2 * lmax), "--Kmax", str(2 * lmax),
            "--vee-scale", str(vee_scale),
            "--pulse", "sin2", "--omega", str(omega), "--E0", str(E0),
            "--cycles", str(n_cycles), "--cep", str(cep),
            "--dt", str(dt_cpp), "--steps", str(steps_cpp),
            "--imag-steps", "5000", "--imag-dt", "0.002",
            "--sample-every", str(sample_every_cpp), "--ent-every", str(sample_every_cpp), "--vn-every", str(sample_every_cpp),
            "--schmidt-k", "12", "--schmidt-csv", sch_cpp,
            "--threads", "4", "--trace-csv", csv_cpp,
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, check=True)
        res_cpp = json.loads(p.stdout)
        with open(csv_cpp) as f:
            cpp_rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
        with open(sch_cpp) as f:
            sch_rows = [float(row["lambda_gs"]) for row in csv.DictReader(f)]

    E0_cpp = res_cpp["imag_final_energy"]
    dE0 = abs(E0_cpp - E0_ref)
    assert len(cpp_rows) == len(py_trace)
    sig_dz = max(abs(x[1]) for x in py_trace)
    sig_az = max(abs(x[2]) for x in py_trace)
    err_dz = max(abs(c["dip_z"] - p[1]) for c, p in zip(cpp_rows, py_trace))
    err_az = max(abs(c["acc_z"] - p[2]) for c, p in zip(cpp_rows, py_trace))
    svn_pairs = [(c["s_vn"], p[3]) for c, p in zip(cpp_rows, py_trace) if c["s_vn"] >= 0.0]
    slin_pairs = [(c["s_lin"], p[4]) for c, p in zip(cpp_rows, py_trace) if c["s_lin"] >= 0.0]
    err_svn = max(abs(a - b) for a, b in svn_pairs)
    err_slin = max(abs(a - b) for a, b in slin_pairs)
    n_sch = min(len(sch_rows), len(gs_schmidt_py), 12)
    err_sch = float(np.max(np.abs(np.array(sch_rows[:n_sch]) - gs_schmidt_py[:n_sch])))

    print(f"  [COMPARE C++ qprop2e vs Indep. Python RK4 (dt_cpp={dt_cpp}, dt_rk4={dt_rk4})]")
    print(f"    E0_py   = {E0_ref:.12f} | E0_cpp  = {E0_cpp:.12f} | |dE0|    = {dE0:.3e}")
    print(f"    Schmidt : top-{n_sch} static eigenvalues max|err| = {err_sch:.3e}")
    print(f"    dip_z   : max|err|={err_dz:.3e} (rel={err_dz/sig_dz:.3e}, sig={sig_dz:.3e})")
    print(f"    acc_z   : max|err|={err_az:.3e} (rel={err_az/sig_az:.3e}, sig={sig_az:.3e})")
    print(f"    S_vN    : {len(svn_pairs)} pts | end_py={svn_pairs[-1][1]:.10f} | end_cpp={svn_pairs[-1][0]:.10f} | max|err|={err_svn:.3e}")
    print(f"    S_lin   : {len(slin_pairs)} pts | end_py={slin_pairs[-1][1]:.10f} | end_cpp={slin_pairs[-1][0]:.10f} | max|err|={err_slin:.3e}")

    assert dE0 < 1e-8, f"E0 mismatch: {dE0}"
    assert err_sch < 1e-6, f"Schmidt mismatch: {err_sch}"
    assert err_dz / sig_dz < 1e-4, f"dip_z mismatch: {err_dz/sig_dz}"
    assert err_az / sig_az < 1e-4, f"acc_z mismatch: {err_az/sig_az}"
    assert err_svn < 1e-4 and err_slin < 1e-4, f"Entropy mismatch: {err_svn}, {err_slin}"
    return {
        "lmax": lmax, "n_chan_cpp": res_cpp["n_chan"], "dim_m0_py": dim_m0,
        "dE0": dE0, "err_schmidt_top12": err_sch,
        "rel_dz": err_dz / sig_dz, "rel_az": err_az / sig_az,
        "err_svn": err_svn, "err_slin": err_slin,
    }


if __name__ == "__main__":
    r1 = run_independent_3d_lg_vs_cpp(lmax=1, dt_cpp=0.002, dt_rk4=0.0005, t_total=2.0)
    r2 = run_independent_3d_lg_vs_cpp(lmax=2, dt_cpp=0.002, dt_rk4=0.0005, t_total=1.5)
    print("\n=== LAYER 1 (3D+3D LENGTH GAUGE: P1 & P3) FINAL VERDICT: ALL PASSED ===")
    print(json.dumps({"lmax1_full_vee1_lg": r1, "lmax2_full_vee1_lg": r2}, indent=2))
