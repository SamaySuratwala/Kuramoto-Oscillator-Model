# Kuramoto-Sakaguchi Oscillator Network v4

Online Adaptive ODE, Colored Student-t SDE + Online Adaptive Conformal Inference (ACI), Exact Penalized L2 Structural Changepoints (`2008-2026`), Macro Yield-Curve Regimes, and End-to-End Raw-uV Hilbert EEG.

**Author:** Samay Suratwala

---

## Core Empirical Findings

1. **Online Adaptive Kuramoto (21-day rolling, zero look-ahead) beats both `K = 0` and Persistence across all 8 OOS years (`2019-2026`, `1,996` trading days):**
   - `R_obs = 0.8346` | **`R_adaptive = 0.8257`** | `R_uncoupled = 0.7993`
   - **`CPE_adaptive = 19.80 deg`** vs `CPE_uncoupled = 22.10 deg` (`-2.30 deg`) vs `CPE_persistence = 23.24 deg` (`-3.44 deg`)
2. **Complete 5-Stage Stochastic SDE Calibration Hierarchy on S^1 (`2019-2026`, `1,996` trading days, strictly causal):**
   - **Static Gaussian Indep / Correlated SDE:** collapses (`R = 0.3442 / 0.3590`, `13.88% / 15.23%` 90%-PI coverage) due to `atan2` origin-crossing spikes and multi-year regime drift.
   - **Adaptive Robust-MAD Gaussian SDE (v3, `3-sigma` MAD clip):** eliminates order-parameter collapse (`R = 0.8210`) and lifts 90%-PI coverage to **`44.64%`** (width `0.0698`), exposing unmodeled autocorrelation and heavy tails.
   - **Adaptive Colored Student-t SDE (v4, causal AR(1) `phi = 0.8543`, Student-t `nu = 4.60`):** lifts raw coverage to **`55.56%`** (width `0.2163`), while exposing negative Jensen downward drift (`R = 0.7718` vs `0.8346`) inherent to symmetric additive noise on S^1.
   - **Adaptive Colored Student-t SDE + Online Adaptive Conformal Inference (Gibbs & Candes 2021 ACI, `gamma = 0.02`, 126d causal window):** closes the gap completely to **`89.08%`** nominal 90%-PI coverage (width `0.3249`) with provable zero look-ahead.
3. **Exact Penalized L2 Structural Changepoints (`detect_changepoints_exact_l2`, dynamic programming optimal partitioning) + Macro Regime Test:**
   - Unsupervised L2 changepoints on rolling `K(t)` detect `5` exact structural breaks: **`2014-05-21`**, **`2015-07-23`** (Fed liftoff prep), **`2017-11-28`** (QT/Powell transition), **`2020-11-05`** (COVID ZIRP), and **`2022-09-12`** (75 bps tightening peak).
   - Unsupervised L2 changepoints on directed `Short->Long` flow asymmetry (`K_{S->L} - K_{L->S}`) detect `5` regime shifts: **`2013-02-15`** (Taper Tantrum), **`2016-09-23`**, **`2021-11-08`** (inflation pivot), **`2023-12-14`** (Dec 2023 FOMC pivot), and **`2025-03-21`**.
   - Newey-West HAC regression of coupling level `K(t)` on inversion, `|d12M FEDFUNDS|`, and 20d 10Y vol gives **`R2 = 0.0397`** (`p = 0.14-0.59`, honest null for static level of `K`, confirming the macro signal lives in directed flow asymmetry rather than scalar `K`).
4. **End-to-End Raw-uV Muse EEG Verified (`r = 0.9667`):** [`preprocess_raw_eeg.py`](preprocess_raw_eeg.py) processes all `23` usable raw Muse electrode uV trials (Jordan J. Bird et al., IEEE 2018) through 4th-order zero-phase SOS Butterworth `8-12 Hz` bandpass + Hilbert analytic phase + `1.0s` edge trim (`fs = 250.0 Hz`, `307,388` trimmed samples), matching legacy `R_obs` at **`r = 0.9667`** (`0.5580` vs `0.5571`). Eliminates v1's `0.9012` over-sync (`R_sim = 0.4954` vs `R_obs = 0.5674`, `K=0 = 0.4415`, **`73.9%` beat surrogate `p < 0.05`**, `CPE = 85.33 deg` vs `90.00 deg` S^1 null).

---

## Verified Summary Table

| Experiment | Metric | Observed | Kuramoto v4 | Uncoupled (`K=0`) | Persistence | Null / Surrogate |
|---|---|---:|---:|---:|---:|---:|
| Treasury 1Y Static (`2019`, `252d`) | `R` / `CPE` | `0.9267` | `0.9326` / `100.96 deg` | `0.5005` / `76.26 deg` | `n/a` / `61.69 deg` | `0.2810` (`p=0.0020`) / `90.00 deg` |
| **Treasury Full Adaptive ODE (`2019-26`, `1,996d`, `21d` step)** | `R` / `CPE` | **`0.8346`** | **`0.8257` / `19.80 deg`** | `0.7993` / `22.10 deg` | `n/a` / `23.24 deg` | `0.2810` / `90.00 deg` |
| Treasury Static SDE Indep / Corr (`200` paths) | `R` (90% cov) | `0.8346` | `0.3442` (`13.9%`) / `0.3590` (`15.2%`) | `n/a` | `n/a` | `0.2810` |
| Treasury Adaptive Robust-MAD Gaussian SDE (v3) | `R` (90% cov) | `0.8346` | `0.8210` (`44.64%`, w=`0.070`) | `n/a` | `n/a` | `0.2810` |
| Treasury Adaptive Colored Student-t SDE (v4) | `R` (90% cov) | `0.8346` | `0.7718` (`55.56%`, w=`0.216`) | `n/a` | `n/a` | `0.2810` |
| **Treasury Colored Student-t SDE + Online ACI (v4)** | **90% PI cov (width)** | **`0.8346`** | **`89.08%` (w=`0.325`)** | `n/a` | `n/a` | **Nominal `90.0%`** |
| Raw-uV Hilbert EEG (`23` trials, `1,000`-samp eval) | `R` / `CPE` | `0.5674` | `0.4954` / `85.33 deg` | `0.4415` / `n/a` | `n/a` | `73.9%` `< 0.05` / `90.00 deg` |

---

## Artifacts and Reproducibility

* **Multi-Page Vector PDF Report:** `output/Kuramoto_Technical_Report.pdf`
* **Interactive 60-FPS Unit-Circle Phase Simulator:** `output/interactive_kuramoto_lab.html` (generated via `python build_interactive_ui.py`; live HTML5 Canvas `e^{i\theta_k(t)}` & `R(t)` simulator with Treasury, PJM 12-Hub, EEG & Uncoupled Null presets)
* **Key Figures:** `fig_kuramoto_v4_student_t_and_changepoints.png`, `fig_treasury_sde_and_adaptive.png`, `fig_macro_coupling_regimes.png`, `fig_treasury_oos_1y.png`, `fig_treasury_K_delta.png`, `fig_treasury_causal_phase.png`, `fig_eeg_oos_summary.png`
* **Reproducibility:**
  ```bash
  pip install -r requirements.txt pytest ruff statsmodels
  python -u preprocess_raw_eeg.py   # regenerates gitignored 32.9 MB data/eeg_hilbert_verified.csv
  ruff check .
  pytest -v
  python -u run_pipeline.py
  ```
  All `13/13` unit tests verify wrap bounds, `-delta_ij` equilibrium, planted-truth ODE recovery, causal zero-lookahead phase extraction, Hilbert `10 Hz` phase recovery, surrogate nulls, static SDE bounds, adaptive ODE zero-lookahead, adaptive robust-MAD SDE spike immunity, exact L2 structural changepoints, colored Student-t SDE zero-lookahead, Online ACI calibration, and populated interactive Table 2 structural changepoints.

## Cross-Platform Unification, Provenance, and License
* **Cross-Platform Unification:** The causal phase extraction, trigonometric Ridge coupling ID, and FFT surrogate-null architecture is unified directly inside [`phys-quant-engine`](https://github.com/SamaySuratwala/phys-quant-engine) (`src/physquant/models/phase_coupling.py`) across 7 physical commodities (`CL, BZ, RB, HO, NG, HG, GC`, `z = +17.7 sigma`, `p = 0.0083`), and extended in **Gen 5.2 3-Grid Fusion** (`PJM 12-Hub R = 0.8896`, `z = +42.19`; `ENTSO-E 8-Zone R = 0.7361`, `z = +15.11`; `MISO 8-Hub R = 0.8330`, `z = +15.04`).
* **Provenance:** Independently rebuilt and audited solo from a Spring 2026 UNC `MATH 383L` prompt (original v1 course context included Adithiya Kumaran, Henry Salkever, Jeremy Kim, and Samay Suratwala; AI coding tools assisted plotting and the v3/v4 rebuild). MIT License: see [LICENSE](LICENSE).
