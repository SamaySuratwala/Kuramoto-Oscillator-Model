# Kuramoto Oscillator Model v2

**Synchronization & Directed Phase-Coupling Analysis of U.S. Treasury Yields (2008–2026) and Alpha-Band EEG**

* **Author (v2 Mathematical Audit & Refactor):** Samay Suratwala
* **Original Course Team (UNC MATH 383L, Spring 2026):** Adithiya Kumaran, Henry Salkever, Jeremy Kim, and Samay Suratwala
* **AI Disclosure:** Claude Opus 4.7 assisted plotting/EEG cleaning in the original Spring 2026 MATH 383L project; Antigravity assisted this v2 mathematical audit, verification tests, and refactor.

---

## Executive Verdict (Brutal Scientific Honesty)

This v2 rebuild corrects every mathematical, statistical, and leakage defect identified in the v1 audit and extends the U.S. Treasury par yield curve through **December 24, 2026** (`4,745` trading days).

**Key honest finding:** Directed Kuramoto coupling identified strictly out-of-sample via exact trigonometric Ridge regression **reproduces bulk synchronization (`R`) dramatically better than uncoupled (`K = 0`) and circular-shift surrogate nulls** in both Treasury yields (`R_sim = 0.9326` vs `R_obs = 0.9267`, uncoupled `0.5005`, surrogate `p = 0.0020`) and alpha-band EEG (`R_sim = 0.5293` vs `R_obs = 0.5613`, uncoupled `0.4251`, `73.9%` of segments beating surrogate `p < 0.05`). **However, pointwise out-of-sample trajectory forecasting (Circular Phase Error, `CPE`) does NOT beat simple persistence on Treasury yields** (`100.96°` vs `61.69°` persistence at 1Y; `93.87°` vs `94.95°` full test) and only marginally improves over `90.00°` random `S¹` null on EEG (`87.07°` vs `87.80°` uncoupled and `90.04°` persistence). Bulk phase locking is real; deterministic long-horizon phase forecasting of stochastic yields and noisy scalp EEG is not.

---

## What v2 Fixed vs. v1

| Defect in v1 | v2 Fix | Verified Verification |
|---|---|---|
| Backwards phase-delay sign `+delta_ij` (pushed system to `-delta_ij`) | Corrected to `-delta_ij` (`dθ_i/dt = ω_i - Σ K_ij sin(θ_i - θ_j - δ_ij)`) | `test_phase_delay_sign_equilibrium` |
| Degenerate telescoping `ω_i = {0, π/3910}` on bounded sawtooth | Exact trigonometric Ridge ODE identification on wrap-safe central phase velocities | `test_planted_truth_synthetic_recovery` (`<1e-3` recovery) |
| 90-day `center=True` look-ahead + global `find_peaks` | Strictly causal full-circle `[-π, π)` state-space phase: `θ_i(t) = atan2(-z_v, z_x)` via trailing EMAs & rolling z-scores | `test_causal_yield_phase_zero_lookahead` |
| Half-circle null trap (`E[R_10] = 0.6743`, `CPE_null = 60.00°`) | Full-circle `S¹` (`E[R_10] = 0.2810`, `CPE_null = 90.00°`) + 500 circular-shift surrogates | `test_null_benchmarks_detect_sync_vs_noise` |
| Unmatched EEG full-trial obs vs 3k-sample sim & `R_sim = 0.9012` explosion | Strict 50/50 chronological split with matched `1,000`-sample eval window | EEG `R_sim = 0.5293` vs `R_obs = 0.5613` |
| `365.0`/`365.25` day axes & `t = 0` jump in yield plot | `252` trading days/yr & anchored `cos(θ)` cycle projection using train-only bandpass cycle std | `fig_treasury_oos_1y.png` |
| Missing `omega`/`K`/`delta` inner CV | Inner 70/30 split inside `TRAIN (2008–2018)` only (never touching `2019–2026` test) | Selected `λ = 1.0` |
| Missing co-authors, AI disclosure, tests, CI | Restored full `MATH 383L` team + AI disclosure + `pytest` + `ruff` + GitHub Actions CI | `5 passed`, `0` lint errors |

---

## Verified Results (`2008–2026`)

### 1. U.S. Treasury Par Yield Curve (`2008-01-02` to `2026-12-24`, `4,745` days)
* **Splits:** `4,619` causal phase days | Train `2008–2018` (`2,623` days) | Test `2019-01-02` to `2026-12-24` (`1,996` days) | Inner-CV `λ = 1.0`
* **In-Sample Velocity Fit:** Mean velocity `R² = 0.0055`, mean off-diagonal `K_ij = 0.00163 rad/day`, mean `|δ_ij| = 1.467 rad`
* **Rolling 2Y Coupling Regime (`504`-day causal window):** `K_ij` spans `0.00171` to `0.00601 rad/day` (peak **`2015-01-23`**); rolling `R_obs` spans `0.5336` to `0.9167`

| Evaluation Window | `R_obs` | `R_sim` (Kuramoto v2) | `R_sim` (Uncoupled `K=0`) | `S¹` Uniform Null | Surrogate `p` | `CPE` Kuramoto | `CPE` Uncoupled | `CPE` Persistence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **OOS 1Y (252d, Full Delay)** | **`0.9267`** | **`0.9326`** | `0.5005` | `0.2810` | `0.0020` | `100.96°` | `76.26°` | **`61.69°`** |
| **OOS 1Y (252d, Zero Delay)**\* | `0.9267` | `0.9083` | `0.8407` | `0.2810` | `0.0020` | `96.76°` | `93.35°` | `61.69°` |
| **OOS Full Test (1,996d)** | `0.8346` | `0.4353` | `0.3256` | `0.2810` | `0.0020` | `93.87°` | **`92.04°`** | `94.95°` |

*\*`oos_1y_zero_delay` refits `ω_i` jointly with `K_ij sin(θ_j - θ_i)` (no `cos` terms), so its `K=0` baseline uses that zero-delay model's `ω_i`.*

### 2. Alpha-Band EEG (`23` segments, `4` subjects, `fs = 250 Hz`, 50/50 split, `1,000`-sample matched eval)
* **Mean Dominant Frequency:** `10.00 Hz` (center of alpha band) | Train velocity `R² = 0.0094` | Mean `K_ij = 0.00499`
* **Order Parameter:** `R_obs = 0.5613` | **`R_sim` (Kuramoto v2) = `0.5293`** | `R_sim` (Uncoupled `K=0`) = `0.4251` | `S¹` Uniform Null (`N=4`) = `0.4497`
* **Surrogate Significance:** **`73.9%` (`17/23`)** of segments exceed circular-shift surrogate `p95` (`p < 0.05`)
* **Mean OOS Trajectory `CPE`:** Kuramoto v2 **`87.07°`** | Uncoupled `87.80°` | Persistence `90.04°` | Random `S¹` Null `90.00°`

---

## Key Figures

| Figure | Description |
|---|---|
| `output/fig_treasury_causal_phase.png` | 2008–2026 yields vs. strictly causal full-circle phase with train/test split |
| `output/fig_treasury_K_delta.png` | Directed coupling `K_ij` and `-δ_ij` equilibrium lag matrices across 10 tenors |
| `output/fig_treasury_regime_coupling.png` | Rolling 2Y causal coupling `K_ij` and synchronization `R_obs` (2010–2026) |
| `output/fig_treasury_oos_1y.png` | 2019 strict OOS `R(t)` (Kuramoto vs `K=0` vs Null) and anchored `cos(θ)` 10Y projection |
| `output/fig_eeg_oos_summary.png` | EEG OOS CPE comparison and annotated subject × cognitive-state `R_obs` heatmap |

---

## Reproducibility

```bash
pip install -r requirements.txt pytest ruff
ruff check .
pytest -v
python -u run_pipeline.py
```

Data provenance: `data/rates_data.csv` (2008–2023 historical archive) merged with official U.S. Department of the Treasury daily par yield curve CSVs (`treasury_2024.csv`, `treasury_2025.csv`, `treasury_2026.csv`); `data/subject{a,b,c,d}_alpha_phase.csv` from the original MATH 383L project archive. Raw EEG Butterworth/Hilbert preprocessing scripts from the upstream source are still noted as pre-extracted inputs.
