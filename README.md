# Kuramoto–Sakaguchi Oscillator Network v3

**Online Adaptive ODE, Stochastic SDE Diagnostics, Macro Yield-Curve Regimes (`2008–2026`), and End-to-End Raw-μV Hilbert EEG**

* **Author (Solo v3 Engineering Rebuild & Audit):** Samay Suratwala *(assisted by Antigravity)*
* **Origin Note:** Independently rebuilt, extended, and mathematically audited from scratch from a Spring 2026 UNC `MATH 383L` course prompt (original v1 course context included Adithiya Kumaran, Henry Salkever, Jeremy Kim, and Samay Suratwala; Claude Opus 4.7 assisted v1 plotting).

---

## Executive Verdict (Brutal Scientific Honesty)

1. **Online Adaptive Kuramoto (`21`-day rolling, ZERO look-ahead) beats BOTH `K = 0` and Persistence across ALL 8 OOS years (`2019–2026`, `1,996` trading days):**
   - `R_obs = 0.8346` | **`R_adaptive = 0.8257`** | `R_uncoupled = 0.7993`
   - **`CPE_adaptive = 19.80°`** vs `CPE_uncoupled = 22.10°` (`-2.30°`) vs `CPE_persistence = 23.24°` (`-3.44°`)
2. **Static Constant-Parameter Models Replicate 1Y Sync, Then Fail Over 8 Years:** Static Ridge-ID reproduces 2019 1Y sync (`R_sim = 0.9326` vs `R_obs = 0.9267`, `K=0 = 0.5005`, `500`-surrogate `p = 0.0020`), **but fails pointwise 1Y trajectory forecasting (`CPE = 100.96°` vs `61.69°` persistence)** and collapses in **additive-noise Euler–Maruyama SDEs** (Independent `R = 0.3442`, `13.9%` coverage; Correlated Cholesky `ρ̄ = 0.182`, `R = 0.3590`, `15.2%` coverage) due to `atan2` zero-crossing velocity spikes and nonstationary regime shifts.
3. **Macro Yield-Curve Regime Test (Honest Null + Visual Flow Flip):** Newey-West HAC regression of total coupling magnitude `K(t)` on curve inversion, `|Δ12M FEDFUNDS|`, and `20d` 10Y vol yields **`R² = 0.0397`** (`p = 0.14–0.59`, null for level of `K`), while directed flow asymmetry (`K_{Short→Long} - K_{Long→Short}`) flips sharply across the 2022–2024 Fed cycle (`-2.7e-3` entering inversion → `+3.7e-3` during dis-inversion).
4. **End-to-End Raw-μV Muse EEG Verified (`r = 0.9667`):** [`preprocess_raw_eeg.py`](preprocess_raw_eeg.py) downloads/processes all `23` usable raw Muse electrode μV trials (Jordan J. Bird et al., IEEE 2018) through **4th-order zero-phase SOS Butterworth `8–12 Hz` + Hilbert analytic phase + `1.0s` edge trim** (`fs = 250.0 Hz`, `307,388` trimmed samples), matching legacy `R_obs` at **`r = 0.9667`** (`0.5580` vs `0.5571`). Eliminates v1's `0.9012` over-sync (`R_sim = 0.4954` vs `R_obs = 0.5674`, `K=0 = 0.4415`, **`73.9%` beat surrogate `p < 0.05`**, `CPE = 85.33°` vs `90.00°` `S¹` null).

---

## Verified Summary Table

| Experiment | Metric | Observed | Kuramoto v3 | Uncoupled (`K=0`) | Persistence | Null / Surrogate |
|---|---|---:|---:|---:|---:|---:|
| Treasury 1Y Static (`2019`, `252d`) | `R` / `CPE` | `0.9267` | `0.9326` / `100.96°` | `0.5005` / `76.26°` | `—` / `61.69°` | `0.2810` (`p=0.0020`) / `90.00°` |
| **Treasury Full Adaptive (`2019–26`, `1,996d`, `21d` step)** | `R` / `CPE` | **`0.8346`** | **`0.8257` / `19.80°`** | `0.7993` / `22.10°` | `—` / `23.24°` | `0.2810` / `90.00°` |
| Treasury Static SDE Indep / Corr (`200` paths) | `R` (90% cov) | `0.8346` | `0.3442` (`13.9%`) / `0.3590` (`15.2%`) | `—` | `—` | `0.2810` |
| Raw-μV Hilbert EEG (`23` trials, `1,000`-samp eval) | `R` / `CPE` | `0.5674` | `0.4954` / `85.33°` | `0.4415` / `—` | `—` | `73.9%` `< 0.05` / `90.00°` |

---

## Artifacts & Reports

* **Multi-Page Vector PDF Report:** `output/Kuramoto_Technical_Report.pdf`
* **Key Figures:** `fig_treasury_sde_and_adaptive.png`, `fig_macro_coupling_regimes.png`, `fig_treasury_oos_1y.png`, `fig_treasury_K_delta.png`, `fig_treasury_causal_phase.png`, `fig_eeg_oos_summary.png`
* **Reproducibility:**
  ```bash
  pip install -r requirements.txt pytest ruff statsmodels
  python -u preprocess_raw_eeg.py
  ruff check .
  pytest -v
  python -u run_pipeline.py
  ```
  All `7/7` unit tests verify wrap bounds, `-δ_ij` equilibrium, planted-truth ODE recovery, causal zero-lookahead phase extraction, Hilbert `10 Hz` phase recovery, surrogate nulls, SDE bounds, and adaptive zero-lookahead.

* **Cross-Platform Unification:** The causal phase extraction, trigonometric Ridge coupling ID, and FFT surrogate-null architecture is unified directly inside [`phys-quant-engine`](https://github.com/SamaySuratwala/phys-quant-engine) (`src/physquant/models/phase_coupling.py`) across 7 physical commodities (`CL, BZ, RB, HO, NG, HG, GC`, `z = +17.7σ`, `p = 0.0083`).
* **License:** MIT — see [LICENSE](LICENSE).
