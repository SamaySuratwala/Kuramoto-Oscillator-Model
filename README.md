# Kuramoto-Sakaguchi Oscillator Network v3

Online Adaptive ODE, MAD-Robust Stochastic SDE Diagnostics, Macro Yield-Curve Regimes (`2008-2026`), and End-to-End Raw-uV Hilbert EEG.

**Author:** Samay Suratwala

---

## Core Empirical Findings

1. **Online Adaptive Kuramoto (21-day rolling, zero look-ahead) beats both `K = 0` and Persistence across all 8 OOS years (`2019-2026`, `1,996` trading days):**
   - `R_obs = 0.8346` | **`R_adaptive = 0.8257`** | `R_uncoupled = 0.7993`
   - **`CPE_adaptive = 19.80 deg`** vs `CPE_uncoupled = 22.10 deg` (`-2.30 deg`) vs `CPE_persistence = 23.24 deg` (`-3.44 deg`)
2. **Static Additive SDE Collapse vs. Adaptive Robust-MAD SDE Recovery:**
   - Static Ridge-ID replicates 2019 1Y bulk sync (`R_sim = 0.9326` vs `R_obs = 0.9267`, `K=0 = 0.5005`, `500`-surrogate `p = 0.0020`), but fails 1Y pointwise trajectory forecasting (`CPE = 100.96 deg` vs `61.69 deg` persistence) and collapses in static additive Euler-Maruyama SDEs (Independent `R = 0.3442`, `13.9%` coverage; Correlated Cholesky `R = 0.3590`, `15.2%` coverage) due to `atan2` origin-crossing spikes and regime drift.
   - Replacing static diffusion with a **strictly causal 21-day rolling Adaptive Correlated SDE using 3-sigma MAD-winsorized velocity residuals** (`run_adaptive_kuramoto_sde_oos`) eliminates the order-parameter collapse (**`R_sde_adaptive = 0.8210`** vs `R_obs = 0.8346`) and triples 90%-PI coverage from **`15.2%` to `44.64%`** (mean band width `0.0698`), while honestly exposing residual fat-tailed jump risk beyond Gaussian Brownian diffusion on S^1.
3. **Macro Yield-Curve Regime Test (Honest Null + Flow Asymmetry Flip):** Newey-West HAC regression of total coupling magnitude `K(t)` on curve inversion, `|d12M FEDFUNDS|`, and 20d 10Y vol gives **`R2 = 0.0397`** (`p = 0.14-0.59`, null for level of `K`), while directed flow asymmetry (`K_{Short->Long} - K_{Long->Short}`) flips across the 2022-2024 Fed cycle (`-2.7e-3` entering inversion to `+3.7e-3` during dis-inversion).
4. **End-to-End Raw-uV Muse EEG Verified (`r = 0.9667`):** [`preprocess_raw_eeg.py`](preprocess_raw_eeg.py) processes all `23` usable raw Muse electrode uV trials (Jordan J. Bird et al., IEEE 2018) through 4th-order zero-phase SOS Butterworth `8-12 Hz` bandpass + Hilbert analytic phase + `1.0s` edge trim (`fs = 250.0 Hz`, `307,388` trimmed samples), matching legacy `R_obs` at **`r = 0.9667`** (`0.5580` vs `0.5571`). Eliminates v1's `0.9012` over-sync (`R_sim = 0.4954` vs `R_obs = 0.5674`, `K=0 = 0.4415`, **`73.9%` beat surrogate `p < 0.05`**, `CPE = 85.33 deg` vs `90.00 deg` S^1 null).

---

## Verified Summary Table

| Experiment | Metric | Observed | Kuramoto v3 | Uncoupled (`K=0`) | Persistence | Null / Surrogate |
|---|---|---:|---:|---:|---:|---:|
| Treasury 1Y Static (`2019`, `252d`) | `R` / `CPE` | `0.9267` | `0.9326` / `100.96 deg` | `0.5005` / `76.26 deg` | `n/a` / `61.69 deg` | `0.2810` (`p=0.0020`) / `90.00 deg` |
| **Treasury Full Adaptive ODE (`2019-26`, `1,996d`, `21d` step)** | `R` / `CPE` | **`0.8346`** | **`0.8257` / `19.80 deg`** | `0.7993` / `22.10 deg` | `n/a` / `23.24 deg` | `0.2810` / `90.00 deg` |
| Treasury Static SDE Indep / Corr (`200` paths) | `R` (90% cov) | `0.8346` | `0.3442` (`13.9%`) / `0.3590` (`15.2%`) | `n/a` | `n/a` | `0.2810` |
| **Treasury Adaptive Robust-MAD SDE (`2019-26`, `100` paths)** | `R` (90% cov) | **`0.8346`** | **`0.8210` (`44.64%`)** | `n/a` | `n/a` | `0.2810` |
| Raw-uV Hilbert EEG (`23` trials, `1,000`-samp eval) | `R` / `CPE` | `0.5674` | `0.4954` / `85.33 deg` | `0.4415` / `n/a` | `n/a` | `73.9%` `< 0.05` / `90.00 deg` |

---

## Artifacts and Reproducibility

* **Multi-Page Vector PDF Report:** `output/Kuramoto_Technical_Report.pdf`
* **Key Figures:** `fig_treasury_sde_and_adaptive.png`, `fig_macro_coupling_regimes.png`, `fig_treasury_oos_1y.png`, `fig_treasury_K_delta.png`, `fig_treasury_causal_phase.png`, `fig_eeg_oos_summary.png`
* **Reproducibility:**
  ```bash
  pip install -r requirements.txt pytest ruff statsmodels
  python -u preprocess_raw_eeg.py   # regenerates gitignored 32.9 MB data/eeg_hilbert_verified.csv
  ruff check .
  pytest -v
  python -u run_pipeline.py
  ```
  All `8/8` unit tests verify wrap bounds, `-delta_ij` equilibrium, planted-truth ODE recovery, causal zero-lookahead phase extraction, Hilbert `10 Hz` phase recovery, surrogate nulls, static SDE bounds, adaptive ODE zero-lookahead, and adaptive robust-MAD SDE spike immunity.

## Cross-Platform Unification, Provenance, and License
* **Cross-Platform Unification:** The causal phase extraction, trigonometric Ridge coupling ID, and FFT surrogate-null architecture is unified directly inside [`phys-quant-engine`](https://github.com/SamaySuratwala/phys-quant-engine) (`src/physquant/models/phase_coupling.py`) across 7 physical commodities (`CL, BZ, RB, HO, NG, HG, GC`, `z = +17.7 sigma`, `p = 0.0083`).
* **Provenance:** Independently rebuilt and audited solo from a Spring 2026 UNC `MATH 383L` prompt (original v1 course context included Adithiya Kumaran, Henry Salkever, Jeremy Kim, and Samay Suratwala; AI coding tools assisted plotting and the v3 rebuild). MIT License: see [LICENSE](LICENSE).
