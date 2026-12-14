<div align="center">

<p>
  <strong>English</strong> &nbsp;·&nbsp; <a href="SHOWCASE_ZH.md">简体中文</a>
</p>

<br />

<h1>Full-Dimensional 3D+3D Helium<br />Double-Electron Recombination</h1>

<p>
  <em>Ab initio two-electron time-dependent Schrödinger equation simulations reaching the 270 eV soft-x-ray water window on the Shenzhen LineShine supercomputer.</em>
</p>

<p>
  <a href="https://ruizhu1.github.io/lineshine-tdse/"><strong>🚀 Launch Live 3D Interactive Lab (EN) ↗</strong></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="https://ruizhu1.github.io/lineshine-tdse/zh.html"><strong>交互式 3D 实验室 (中文) ↗</strong></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="#four-core-discoveries"><strong>Key Findings</strong></a>
</p>

<br />

<img src="docs/assets/hero_3d_der_live.svg" alt="Live 3D+3D Helium DER Animation & Real LineShine Spectrum" width="100%" />

<sub><em>Auto-playing vector animation driven by real 2,304-core Shenzhen LineShine HHG &amp; 3D entanglement data (I = 2.0 × 10¹⁵ W/cm², 400 nm). Click <strong>Launch Live 3D Interactive Lab</strong> above for full 360° orbit, intensity switching, and four-way God-Switch controls.</em></sub>

</div>

<br />

---

<div align="center">

| Measured DER Cutoff | Correlation Gain (`vs. V_ee = 0`) | 3D Entanglement Surge | LineShine 4-Node Throughput |
| :---: | :---: | :---: | :---: |
| **`269.6 eV`** | **`1.67 × 10⁵×`** | **`3.55×`** | **`1.416B unk·s⁻¹`** |
| *Water-window threshold (>2× SER)* | *5-order collapse without repulsion* | *S_vN: 0.0602 → 0.2136 (phase-locked)* | *2,304 Kunpeng cores · 5.39× scaling* |

</div>

---

## Why This Matters

In strong-field physics, high-harmonic generation (HHG) has long been governed by the single-active-electron (SAE) cutoff law $E_{\mathrm{SER}} = I_{p1} + 3.17\,U_p$. Yet when electron–electron correlation participates directly in radiative recombination, **two continuum electrons return simultaneously to the $\mathrm{He}^{2+}$ core and merge their kinetic and binding energies into a single extreme-ultraviolet or soft-x-ray photon**—a process known as **double-electron recombination (DER)**, recently observed experimentally in helium at $400\,\mathrm{nm}$ (*Wang et al., Nature Photonics 2026*).

Using our exact hybrid HMPI+OpenMP 3D+3D coupled-channel TDSE solver on the **National Supercomputing Center in Shenzhen (LineShine)**, we perform the first full-dimensional (*ab initio* 3D+3D, up to 88 coupled angular channels and 29.2M complex unknowns) verification of the DER secondary plateau across the experimental intensity ladder—without reduced dimensionality or empirical parameters.

---

## Four Core Discoveries

### 01 · Dual-Cutoff Confirmation into the Water Window
Across $400\,\mathrm{nm}$ intensities $I = 0.90 \to 1.50 \to 2.00 \times 10^{15}\,\mathrm{W/cm^2}$, the measured $-6\,\mathrm{dB}$ DER cutoff scales linearly from **`160.0 eV` → `229.0 eV` → `269.6 eV`**, quantitatively matching the semiclassical Case I (same-half-cycle) and Case II (opposite-half-cycle) cooperative return cutoffs.

| Intensity ($10^{15}\,\mathrm{W/cm^2}$) | $U_p$ (eV) | SER Cutoff (eV) | Measured DER Cutoff (eV) | Gain vs. $V_{ee}=0$ | Gain vs. 3D SAE | Peak 3D $S_{\mathrm{vN}}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.90** | 13.45 | 67.2 | **160.0** | `8.79 × 10⁴×` | `2.55 × 10⁷×` | 0.0749 (`1.24×`) |
| **1.50** | 22.41 | 95.6 | **229.0** | `8.67 × 10⁴×` | `8.90 × 10⁸×` | 0.1250 (`2.08×`) |
| **2.00** | 29.88 | 119.3 | **269.6** | `1.18 × 10⁴×` – `1.67 × 10⁵×` | `5.79 × 10⁹×` – `6.43 × 10¹⁰×` | **0.2136 (`3.55×`)** |

### 02 · Decisive `V_ee = 0` & `K_max = 0` Dissection
Turning off mutual Coulomb repulsion ($V_{ee} = 0$) on the **identical 3D+3D grid** extinguishes the DER plateau by **4–5 orders of magnitude** and forces the von Neumann entanglement entropy to zero ($S_{\mathrm{vN}} \equiv 0$). Retaining only radial monopole screening ($K_{\max} = 0$, $V_{ee} = 1/\max(r_1, r_2)$) cuts angular correlation while preserving the DER shelf, cleanly separating coherent cooperative recombination from lateral $k \ge 1$ scattering.

### 03 · 3.55× Sub-Cycle 3D Quantum Entanglement Burst
Exact 3D reduced-density-matrix Schmidt decomposition tracks $S_{\mathrm{vN}}(t) = -\mathrm{Tr}[\rho_1(t)\ln\rho_1(t)]$ in real time. At $I = 2.0 \times 10^{15}\,\mathrm{W/cm^2}$, mid-pulse entanglement surges **`3.55×`** (`0.0602 → 0.2136`) in strict half-cycle lockstep with the double-continuum population $P_{\mathrm{II}}(t)$ (peaking at `3.17 × 10⁻³`), while live 2,304-core Gabor spectrograms follow the classical Case I/II trajectories cycle by cycle.

### 04 · Algorithmic & Supercomputing Breakthrough
- **Sparse $O(N_{\mathrm{chan}})$ CSR Chebyshev Dipole Propagator**: Replaces $O(N_{\mathrm{chan}}^3)$ dense diagonalization for a **`16.7× – 31.5×`** dipole speedup with exact unitarity.
- **Exchange-Symmetry Single-Transpose ADI (`sym_1trans`)**: Exploits $\phi_{l_1 l_2 L}(r_1, r_2) = (-1)^{l_1+l_2-L}\phi_{l_2 l_1 L}(r_2, r_1)$ to halve cross-node `MPI_Alltoallv` communication (**`-49.5%`** transpose time, **`1.41× – 1.56×`** end-to-end speedup).
- **2,304-Core Scaling & Strict Convergence**: Reaches **`5.29× – 5.39×`** speedup on 4 LineShine Kunpeng nodes (`1.416B` complex unknown-steps/s). Basis expansion (`52 → 88` channels, `29.2M` unknowns) and grid refinement (`Δr: 0.16 → 0.128`, `Δt: 0.010 → 0.008`) converge the DER cutoff to **`0.00% – 0.51%`**.

---

<details>
<summary><strong>Enable Live Interactive 3D Lab on GitHub Pages (1-Click Setup) &amp; Authors</strong></summary>

<br />

1. On GitHub, open **Settings → Pages**.
2. Under **Build and deployment**, select **Deploy from a branch** → Branch **`main`** → Folder **`/docs`** → **Save**.
3. Your live 3D interactive studio goes live permanently at:
   - English: `https://ruizhu1.github.io/lineshine-tdse/`
   - 中文: `https://ruizhu1.github.io/lineshine-tdse/zh.html`

**Authors**: Rui Zhu ([ORCID 0009-0001-9109-8618](https://orcid.org/0009-0001-9109-8618)) & Prof. Marcelo F. Ciappina ([ORCID 0000-0002-1123-6460](https://orcid.org/0000-0002-1123-6460)) · Guangdong Technion–Israel Institute of Technology (GTIIT) & Technion–Israel Institute of Technology.

</details>
