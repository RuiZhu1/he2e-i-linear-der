# lineshine-tdse

![3D+3D Helium DER Live Hero](docs/assets/hero_3d_der_live.svg)

**Exact full-dimensional (3D+3D) two-electron time-dependent Schrödinger equation (TDSE) solvers for correlated high-harmonic generation (HHG) and double-electron recombination (DER) in helium, scaling to 2,304 cores on the Shenzhen NSCCSZ LineShine supercomputer.** Without reduced-dimensionality or active-space approximations, the solver reproduces experimental $400\,\mathrm{nm}$ dual-cutoff HHG spectra reaching the $270\,\mathrm{eV}$ soft-x-ray water window, isolates a $10^4\text{--}10^5$-fold electron--electron correlation enhancement, and tracks real-time 3D two-electron von Neumann entanglement.

**Explore Visually:**
[Interactive 3D Web Lab (EN)](docs/index.html) ([Live GitHub Pages](https://ruizhu1.github.io/lineshine-tdse/)) ·
[交互式 3D 实验室 (中文)](docs/zh.html) ([在线版](https://ruizhu1.github.io/lineshine-tdse/zh.html)) ·
[Visual Showcase (EN)](SHOWCASE_EN.md) ·
[中文图文导览 (ZH)](SHOWCASE_ZH.md)

---

## Key Physics & Computing Highlights

| Measured 3D+3D DER Cutoff | Correlation Gain (vs. $V_{ee}=0$) | Mid-Pulse 3D Entanglement Surge | 4-Node LineShine Scaling |
| :---: | :---: | :---: | :---: |
| **`269.6 eV`** ($I = 2.0\times 10^{15}\,\mathrm{W/cm^2}$) | **`Factor 1.6×10⁴ – 1.7×10⁵`** | **`3.55-fold`** ($S_{\mathrm{vN}}: 0.060 \to 0.214$) | **`93.4% – 96.7%`** efficiency (`2,304` cores) |

- **Sparse $O(N_{\mathrm{chan}})$ Chebyshev Dipole Propagator**: Replaces $O(N_{\mathrm{chan}}^3)$ dense diagonalization for a $16.7\text{--}31.5$-fold dipole speedup at exact unitarity.
- **Exchange-Symmetry Single-Transpose ADI**: Exploits exact two-electron exchange symmetry to cut global inter-node transpose communication in half ($-49.5\%$), delivering $1.42\times 10^9$ grid-element steps/s across 2,304 cores.
- **Strict Convergence & Atomic Benchmarks**: Reproduces the Pekeris helium ground state within $0.015\%$ and converges 3D+3D DER cutoffs within $0.25\%\text{--}0.51\%$ up to $88$ coupled channels ($2.92\times 10^7$ complex wavefunction grid elements).

---

## Repository Map

| Module | What It Contains |
| :--- | :--- |
| [`src/`](src/) + [`include/`](include/) | C++17 OpenMP/MPI solvers: 3D+3D two-electron coupled-channel TDSE (`qprop2e`), 3D single-electron TDSE (`qprop1e`), 1D+1D soft-core helium TDSE (`tdse2e_1d1d`), 2D electron--photon QED solver (`tdse1e_qed`), and shared 4th-order Numerov / Wigner-3j headers. |
| [`paper/`](paper/) | *APL Computational Physics* manuscript (`manuscript_apl_cp.tex`, `refs_apl_cp.bib`, and `Makefile`). |
| [`scripts/`](scripts/) | Paper Fig. 1–4 reproducers, LineShine Donau production launchers, cost estimator, and the deterministic `verify_paper_quality.py` gate (see [`scripts/README.md`](scripts/README.md)). |
| [`tests/`](tests/) | 13-test automated physics, MPI, checkpoint/restart, QED, and elliptical-HHG verification suite (`run_verification_suite.py`) plus a fork+mmap local MPI-3 test harness. |
| [`results/`](results/) | Archived 2,304-core LineShine spectra/traces, convergence JSON audits, 1D+1D benchmarks, and verification summaries used directly by the figure scripts. |
| [`docs/`](docs/) | Interactive 3D WebGL laboratories (`index.html`, `zh.html`), animated hero vector (`assets/hero_3d_der_live.svg`), and archived engineering/HPC reference logs (`archive/`). |

---

## Paper Figures → Exact Reproducible Scripts

Every figure in `paper/manuscript_apl_cp.tex` can be regenerated locally in seconds from archived data under `results/`:

| Paper Figure | Description | Instant Replot Command | Input Dataset(s) |
| :--- | :--- | :--- | :--- |
| **Fig. 1** (`fig9`) | 1D+1D DER benchmark, 3D+3D Pekeris convergence & sparse dipole scaling | `python3 scripts/run_natphot2026_der_study.py --replot-only` | `results/natphot2026/` |
| **Fig. 2** (`fig11`) | Live 3D+3D He DER dissection ($V_{ee}=1$, $K_{\max}=0$, $V_{ee}=0$, 3D SAE) & 2,304-core scaling | `python3 scripts/plot_fig11_live_3d_he_and_sym1trans.py` | `results/lineshine_real/step3/`, `step3_3dhe_{clean,highI}/` |
| **Fig. 3** (`fig12`) | 52→88-channel & fine-grid convergence, 3-intensity water-window scaling, 3D $S_{\mathrm{vN}}(t)$ & Gabor map | `python3 scripts/plot_fig12_3d_convergence_intensity_and_entanglement.py` | `results/lineshine_real/step3_3dhe_{clean,highI,I200,conv}/` |
| **Fig. 4** (`fig10`) | Semiclassical Case I/II trajectories, 1D+1D intensity scaling & continuous $\lambda_{ee}$ correlation dial | `python3 scripts/run_day1_semiclassical_and_1d_scans.py --replot-only` | `results/day1_manuscript/`, `results/natphot2026/` |

---

## Quick Start (3 Commands)

```bash
# 1. Build all C++17 OpenMP solvers locally (add `make mpi` if mpicxx is available)
make all

# 2. Run the 13-test physical, MPI, checkpoint, and QED verification suite
python3 tests/run_verification_suite.py

# 3. Instantly regenerate all 4 manuscript figures from archived datasets
python3 scripts/run_natphot2026_der_study.py --replot-only && \
python3 scripts/plot_fig11_live_3d_he_and_sym1trans.py && \
python3 scripts/plot_fig12_3d_convergence_intensity_and_entanglement.py && \
python3 scripts/run_day1_semiclassical_and_1d_scans.py --replot-only
```

To compile the manuscript and run the deterministic manuscript/figure quality gate:

```bash
make -C paper && python3 scripts/verify_paper_quality.py
```

---

## Deploying on NSCCSZ LineShine

Never store credentials inside the repository (`.gitignore` and `scripts/package_for_lineshine.sh` exclude `.env*`, keys, and binaries).

```bash
# Package clean ~100 KB source tarball locally, then on the LineShine login node:
bash scripts/package_for_lineshine.sh
bash scripts/lineshine_preflight.sh && bash scripts/lineshine_build.sh
dsub -s scripts/lineshine_donau_step3_3d_he_der.sh
```

See [`scripts/README.md`](scripts/README.md) for all Donau production launchers and [`scripts/estimate_lineshine_cost.py`](scripts/estimate_lineshine_cost.py) for core-hour estimates.

---

## Extended Documentation & Archive

Detailed mathematical derivations, pilot-campaign reports, and NSCCSZ LineShine operations/cost calibrations are preserved in [`docs/archive/`](docs/archive/):
- [`docs/archive/PROJECT_PLAN_AND_KNOWLEDGE_TRANSFER.md`](docs/archive/PROJECT_PLAN_AND_KNOWLEDGE_TRANSFER.md) — Full architecture, derivations, and development log (ZH/EN)
- [`docs/archive/OPTION_A_AND_B_STUDY_REPORT.md`](docs/archive/OPTION_A_AND_B_STUDY_REPORT.md) — Early NSDR, entanglement, and matter--light QED pilot study report (ZH/EN)
- [`docs/archive/LINESHINE_OPERATIONS_AND_COST_GUIDE.md`](docs/archive/LINESHINE_OPERATIONS_AND_COST_GUIDE.md) — Donau queue model, `isolcpu` NUMA placement, and real-silicon cost calibration (EN)

---

**Authors:** Rui Zhu ([ORCID 0009-0001-9109-8618](https://orcid.org/0009-0001-9109-8618)) & Prof. Marcelo F. Ciappina ([ORCID 0000-0002-1123-6460](https://orcid.org/0000-0002-1123-6460)) · Guangdong Technion--Israel Institute of Technology (GTIIT) & Technion--Israel Institute of Technology.
