# Scripts Guide

Active figure reproducers, NSCCSZ LineShine production launchers, and deterministic verification utilities for `he2e-i-linear-der`. Legacy pilot/trial scripts are preserved under [`archive/`](archive/).

---

## 1. Paper Fig. 1–4 Reproducers (*APL Computational Physics*)

All four manuscript figures can be regenerated locally in seconds directly from the archived datasets under `results/` without rerunning C++ TDSE jobs.

| Paper Figure | Script | Instant Replot Command | Input Dataset(s) | Output PDF / PNG |
| :--- | :--- | :--- | :--- | :--- |
| **Fig. 1** | `run_natphot2026_der_study.py` | `python3 scripts/run_natphot2026_der_study.py --replot-only` | `results/natphot2026/` | `figures/fig9_natphot2026_der_replication_and_vee_switch.{pdf,png}` |
| **Fig. 2** | `plot_fig11_live_3d_he_and_sym1trans.py` | `python3 scripts/plot_fig11_live_3d_he_and_sym1trans.py` | `results/lineshine_real/step3/`, `step3_3dhe_clean/`, `step3_3dhe_highI/` | `figures/fig11_live_3d_he_der_and_2304c_scaling.{pdf,png}` |
| **Fig. 3** | `plot_fig12_3d_convergence_intensity_and_entanglement.py` | `python3 scripts/plot_fig12_3d_convergence_intensity_and_entanglement.py` | `results/lineshine_real/step3_3dhe_{clean,highI,I200,conv}/` | `figures/fig12_3d_convergence_scaling_entanglement_gabor.{pdf,png}` |
| **Fig. 4** | `run_day1_semiclassical_and_1d_scans.py` | `python3 scripts/run_day1_semiclassical_and_1d_scans.py --replot-only` | `results/day1_manuscript/`, `results/natphot2026/` | `figures/fig10_day1_semiclassical_intensity_and_vee_dial.{pdf,png}` |

---

## 2. LineShine Build & Production Launchers

Targeted for **Shenzhen NSCCSZ LineShine** (`608`-core ARMv8+SVE LX2 nodes, Donau `#DSUB` scheduler, `HPCKit 25.2.1` + `HMPI 2.3.0`).

| Script | Role |
| :--- | :--- |
| `package_for_lineshine.sh` | Builds a minimal upload tarball under `dist/` (explicitly excludes `.env*`, keys, binaries, and large outputs). |
| `lineshine_preflight.sh` | Read-only login-node environment inspector (Donau, HPCKit, Conda, CPU/NUMA topology). |
| `lineshine_build.sh` | Compiles OpenMP and HMPI binaries (`-march=armv8-a+sve`) for LX2 compute nodes. |
| `lineshine_donau_step3_scaling_profile.sh` | 1–4 node (`576–2,304` compute cores) sparse-dipole profiling and single- vs. two-transpose strong scaling. |
| `lineshine_donau_step3_3d_he_der.sh` | 2–4 node 3D+3D He 4-way correlation dissection (`I = 0.90 × 10^{15}` W/cm²). |
| `lineshine_donau_3d_he_der_highI_4n.sh` | 4-node (`2,304`-core) 3D+3D He DER campaign (`I = 1.50 × 10^{15}` W/cm²). |
| `lineshine_donau_3d_he_I200_and_dr12_4n.sh` | 4-node (`2,304`-core) water-window (`I = 2.00 × 10^{15}` W/cm²) and fine-grid (`Δr = 0.128`, `Δt = 0.008`) runs. |
| `lineshine_donau_3d_he_convergence_4n.sh` | 4-node (`2,304`-core) 88-channel angular convergence campaign (`29.2M` wavefunction grid elements). |
| `lineshine_donau_marcelo_qprop1e.sh` | 1-node (`608`-core) Phase-1 single-electron TDSE validation and scaling job. |
| `lineshine_donau_1e_ellipticity_1n.sh` | 1-node 3D single-electron elliptical-polarization HHG sweep (`Antoine et al., 1996` benchmark). |

---

## 3. Validation, Quality Gate & Utilities

| Script | Role |
| :--- | :--- |
| `verify_paper_quality.py` | Deterministic anti-slop quality gate checking `paper/manuscript_apl_cp.tex`, LaTeX compile logs, and Paper Figs. 1–4. |
| `estimate_lineshine_cost.py` | Live-calibrated LineShine wall-time, memory, and core-hour estimator CLI. |
| `run_marcelo_qprop1e_validation.py` | Strict Phase-1 single-electron validation suite (odd-only HHG, `Norm(t)`, serial/OpenMP/MPI equivalence -> `fig6`). |
| `plot_fig13_1e_ellipticity_antoine1996.py` | Plots the converged 3D single-electron elliptical-polarization HHG benchmark (`fig13`). |
| `analyze_qed_majorization.py` | Energy-constrained Fock and displaced-threshold majorization witness analyzer for `tdse1e_qed` (invoked by `tests/run_verification_suite.py`). |
| `lineshine_trial_scaling_1216c.sh` | Local MPI dry-run harness retained for `tests/run_verification_suite.py` (Test 12). |

---

## Archive

Superseded early pilot scripts (legacy SLURM template, initial trial/bonus/OpenMP diagnostic launchers, pilot figure scripts `fig1–fig8`, and the legacy IOP Overleaf packager) are archived in [`scripts/archive/`](archive/) for historical reproducibility.
