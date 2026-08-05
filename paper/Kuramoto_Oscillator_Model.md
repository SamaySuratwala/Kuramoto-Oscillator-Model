# Kuramoto Oscillator Model: Synchronization Statistics versus Trajectories in Treasury Yields and EEG Alpha Phases

**Author:** Samay Suratwala  
**Date:** 2026  
**Copyright:** (c) 2026 Samay Suratwala — MIT License  

---

## Abstract

We apply a **modified Kuramoto model** with data-driven natural frequencies, a non-uniform coupling matrix, and pairwise phase delays to two phase-valued systems: (i) U.S. Treasury constant-maturity yields after 2008, with phases extracted by peak–trough interpolation of 90-day smoothed rates, and (ii) pre-extracted EEG alpha-band phases from four Muse electrodes across four subjects and three mental states. Parameters are estimated once per analysis window and held constant; dynamics are integrated with `scipy.integrate.solve_ivp`. Evaluation emphasizes circular statistics—the Kuramoto order parameter \(R(t)\), pairwise phase-locking value (PLV), and mean absolute circular phase error (CPE) between observed and re-simulated phases.

On Treasury data, observed synchronization is strong (\(R_\mathrm{obs}=0.8348\pm 0.1469\); mean off-diagonal PLV \(=0.6889\)), yet historical re-simulation under constant parameters yields CPE \(=1.0934\) rad (\(62.65^\circ\)). On EEG, across 23 subject–state–trial segments, mean \(R_\mathrm{obs}=0.5571\) while mean \(R_\mathrm{sim}=0.9012\), and mean CPE \(=89.39^\circ\) (median \(87.89^\circ\)). A detailed concentrating-state segment shows CPE \(=92.99^\circ\) with simulated PLV inflated relative to data (0.9867 vs 0.2404 on the comparison window). **Primary result:** a constant-parameter modified Kuramoto can live in a high-synchronization regime and can reproduce some bulk coupling structure, but it does **not** track observed phase trajectories; for EEG it systematically over-synchronizes. Trajectory mismatch is reported as a scientific finding, not a cosmetic defect.

**Keywords:** Kuramoto model; phase synchronization; Treasury yield curve; EEG alpha; phase-locking value; circular statistics

---

## 1. Introduction

The classical Kuramoto model describes the collective phase dynamics of \(N\) weakly coupled limit-cycle oscillators [1,2]. Its order parameter \(R\) quantifies global synchrony and has been used from physics to neuroscience. Financial yield curves and multi-channel EEG both exhibit oscillatory or quasi-cyclic structure in suitable embeddings, motivating a common phase-coupled description.

This work revisits that idea with a **modified** Kuramoto system: non-uniform couplings \(K_{ij}\), pairwise phase delays \(\delta_{ij}\), and empirically estimated natural frequencies \(\omega_i\). Unlike a purely theoretical study, parameters are fit from data and then frozen. The central research questions are:

1. Can a constant-parameter modified Kuramoto reproduce **synchronization statistics** (\(R\), PLV) of Treasury maturity phases and EEG alpha phases?
2. Does the same model reproduce **pointwise phase trajectories**, as measured by circular phase error?
3. How do these answers differ between a slowly varying financial panel and nonstationary neural segments?

We deliberately separate (1) and (2). Many applied Kuramoto studies showcase simulated waveforms; we treat trajectory error as a first-class metric and accept that bulk sync statistics may be only partially matched.

---

## 2. Data

### 2.1 Treasury yields

Daily U.S. Treasury constant-maturity yields were taken from the project file `rates_data.csv` (U.S. Treasury Daily Treasury Rate Archives [3]). Columns used:

`date`, `3 mo`, `6 mo`, `1 yr`, `2 yr`, `3 yr`, `5 yr`, `7 yr`, `10 yr`, `20 yr`, `30 yr`.

There is **no** 1-month series in the file. After filtering to dates strictly after 2008-01-01, the analysis window is **2008-01-02 through 2023-12-29** (\(N=4000\) rows). Missingness in the filtered numeric panel is zero for these ten series. Anchor levels for illustrative rate reconstruction are the last observed row (2023-12-29), not an external “current market” snapshot.

### 2.2 EEG alpha phases

Pre-extracted alpha-band phase time series for four subjects are provided as `subject{a,b,c,d}_alpha_phase.csv`, derived from the public EEG Brainwave Dataset (mental state) on Kaggle [4]. Columns:

`timestamps`, `state`, `trial`, `TP9_phase`, `AF7_phase`, `AF8_phase`, `TP10_phase`.

States are `concentrating`, `neutral`, and `relaxed`. Across all present subject–state–trial cells, the median sampling rate estimated from timestamp differences is **250.00 Hz** (reported median 250.0032 Hz in segment diagnostics). The pipeline analyzes **23** segments (all available cells); subject **d** has no concentrating trial 2. The detailed case study uses subject **a**, concentrating, trial 1 (\(n=15192\) samples; first 3000 used for trajectory comparison).

### 2.3 Data cleaning summary

**Rates:** drop unnamed index column; parse dates; restrict post-2008; keep the ten maturity columns.  
**EEG:** no additional filtering or Hilbert transform in this repository—phases are consumed as given; segments are defined by `(subject, state, trial)` without concatenating trials.

---

## 3. Methods

### 3.1 Modified Kuramoto dynamics

For phases \(\theta_i(t)\), \(i=1,\ldots,N\),

\[
\frac{\mathrm{d}\theta_i}{\mathrm{d}t}
=
\omega_i
-
\sum_{j=1}^{N}
K_{ij}\,\sin\bigl(\theta_i - \theta_j + \delta_{ij}\bigr),
\]

with \(K_{ii}=0\) and \(\delta_{ii}=0\) at integration time. Integration uses `scipy.integrate.solve_ivp` (Radau for Treasury; RK45 for EEG) [5].

### 3.2 Metrics

- **Order parameter:** \(R(t)=\bigl|\frac{1}{N}\sum_j e^{i\theta_j(t)}\bigr|\).
- **PLV:** for each pair, \(\mathrm{PLV}_{ij}=\bigl|\langle e^{i(\theta_i-\theta_j)}\rangle_t\bigr|\); we report the mean off-diagonal entry.
- **Circular phase error (CPE):** mean absolute circular distance between observed and re-simulated phases on a common time grid, reported in radians and degrees.

### 3.3 Treasury pipeline

1. Centered **90-day** rolling mean per maturity.  
2. Peak/trough detection (`scipy.signal.find_peaks`) with prominence \(0.3\times\mathrm{std}\) and minimum distance **180** samples; linear interpolation of phase between trough (\(-\pi/2\)) and peak (\(\pi/2\)).  
3. \(\omega_i\): mean first difference of phase (rad/day).  
4. \(K_{ij}\): residual rate-change correlation (common parallel-shift removed), clipped at 0, scaled by \(c=0.01\); diagonal zeroed for the ODE.  
5. \(\delta_{ij}\): circular mean of \(\theta_i-\theta_j\) (`scipy.stats.circmean`).  
6. **Historical re-simulation** from the first aligned phase vector over \(N_\theta=3911\) steps for CPE / PLV / \(R\) comparison; separate **forward** integration for 5000 days for illustrative curves only.

### 3.4 EEG pipeline

1. Load each subject file; select each `(state, trial)`.  
2. Unwrap phases along time for \(\omega\) (rad/sample); approximate frequency \(\hat f_i = \omega_i f_s/(2\pi)\) with \(f_s=250\) Hz.  
3. \(K_{ij} = 0.05\times\mathrm{PLV}_{ij}\) off-diagonal (scale `EEG_PLV_SCALE`).  
4. \(\delta_{ij}\) as circular mean phase difference.  
5. Simulate from the first sample for \(\min(3000,n)\) steps; CPE on that window.  
6. Sweep all 23 segments; detailed figures for a / concentrating / trial 1.

All constants live at the top of `kuramoto_model.py` and are echoed in `results_summary.json`.

---

## 4. Results

### 4.1 Treasury yields

**Table 1. Treasury synchronization and model–data error (post-2008 window).**

| Quantity | Value |
|----------|------:|
| Date range | 2008-01-02 → 2023-12-29 |
| Trading days \(N\) | 4000 |
| Aligned phase samples \(N_\theta\) | 3911 |
| \(R_\mathrm{obs}\) mean ± std | 0.8348 ± 0.1469 |
| Mean \(R\) under historical re-simulation | 0.9197 |
| Mean \(R\) under forward simulation (5000 d) | 0.9873 ± 0.0050 |
| Mean off-diagonal PLV (observed) | 0.6889 |
| Mean off-diagonal PLV (historical re-sim) | 0.8698 |
| Mean abs. circular phase error | **1.0934 rad (62.65°)** |
| Mean off-diagonal \(K\) (after scale; diag zeroed in ODE) | 0.002166 |
| Mean \(\lvert\delta_{ij}\rvert\) off-diagonal | 0.0567 rad |
| Solver | Radau (`solve_success` true) |

Anchor yields on 2023-12-29 (%): 3 mo 5.40; 6 mo 5.26; 1 yr 4.79; 2 yr 4.23; 3 yr 4.01; 5 yr 3.84; 7 yr 3.88; 10 yr 3.88; 20 yr 4.20; 30 yr 4.03.

Natural frequencies for short tenors are near zero under the peak–trough phase definition (phase confined to \([-\pi/2,\pi/2]\) and largely mean-reverting), while several intermediate tenors share \(\omega\approx 8.03\times 10^{-4}\) rad/day. Coupling concentrates along the maturity diagonal of residual correlations (adjacent tenors).

**Figure 1.** Observed Treasury yields (blue) and peak–trough interpolated phases (orange) for selected maturities after 90-day smoothing.

![Figure 1: Treasury rate vs phase](../output/fig_treasury_rate_vs_phase.png)

**Figure 2.** Estimated residual-correlation coupling matrix \(K_{ij}\) (left; diagonal zeroed in the ODE) and circular-mean phase delays \(\delta_{ij}\) (right).

![Figure 2: Treasury K and delta](../output/fig_treasury_K_delta.png)

**Figure 3.** Order parameter \(R(t)\) from observed phases versus constant-parameter historical re-simulation. Bulk \(R\) remains high in both series, but paths diverge; CPE \(=62.65^\circ\).

![Figure 3: Treasury order parameter](../output/fig_treasury_order_parameter.png)

**Figure 4.** Illustrative forward reconstruction of yield levels from simulated phases and historical amplitudes (**not** a validated forecast).

![Figure 4: Forward rates](../output/fig_treasury_forward_rates.png)

**Interpretation (Treasury).** High \(R_\mathrm{obs}\) indicates that peak–trough phases of different maturities often co-move. Historical re-simulation stays in a high-\(R\) regime (mean 0.9197) and elevates mean PLV (0.8698 vs 0.6889), but CPE of **62.65°** shows that **trajectories are not recovered**. Synchronization *level* and phase *path* are distinct evaluation targets; the constant-parameter model fails the latter.

### 4.2 EEG alpha phases — full sweep

**Table 2. EEG sweep aggregates over 23 segments** (JSON; identical to CSV means).

| Quantity | Value |
|----------|------:|
| Segments OK | 23 (0 skipped) |
| Mean \(R_\mathrm{obs}\) | 0.5571 |
| Mean \(R_\mathrm{sim}\) | 0.9012 |
| Mean off-diagonal PLV\(_\mathrm{obs}\) | 0.1744 |
| Mean CPE | **89.39°** |
| Median CPE | **87.89°** |
| \(f_s\) constant | 250 Hz |
| PLV→\(K\) scale | 0.05 |
| Solver | RK45 |

**Table 3. Means by mental state** (from `eeg_segment_metrics.csv`).

| State | \(n\) segments | Mean \(R_\mathrm{obs}\) | Mean \(R_\mathrm{sim}\) | Mean PLV\(_\mathrm{obs}\) | Mean CPE (°) |
|-------|---------------:|------------------------:|------------------------:|--------------------------:|-------------:|
| concentrating | 7 | 0.5378 | 0.8491 | 0.1485 | 89.59 |
| neutral | 8 | 0.5545 | 0.9220 | 0.1699 | 88.55 |
| relaxed | 8 | 0.5767 | 0.9260 | 0.2015 | 90.07 |

**Table 4. Means by subject** (from CSV).

| Subject | \(n\) | Mean \(R_\mathrm{obs}\) | Mean \(R_\mathrm{sim}\) | Mean PLV\(_\mathrm{obs}\) | Mean CPE (°) |
|---------|------:|------------------------:|------------------------:|--------------------------:|-------------:|
| a | 6 | 0.5589 | 0.9260 | 0.1772 | 89.95 |
| b | 6 | 0.5565 | 0.9086 | 0.1728 | 91.88 |
| c | 6 | 0.5599 | 0.8668 | 0.1779 | 87.14 |
| d | 5 | 0.5525 | 0.9037 | 0.1687 | 88.44 |

**Figure 5.** EEG sweep heatmaps: mean observed \(R\) (left) and mean circular phase error in degrees (right) by subject and state (trial-averaged).

![Figure 5: EEG sweep](../output/fig_eeg_sweep_summary.png)

Across states, mean CPE remains near \(90^\circ\)—consistent with **essentially uncorrelated phase paths** on the circle—while simulated \(R\) exceeds observed \(R\) in every state average (Table 3).

### 4.3 EEG detailed segment

Subject **a**, **concentrating**, trial **1**. Full trial length 15192 samples; trajectory metrics on the **first 3000 samples** unless noted.

**Table 5. Detailed segment (compare window = 3000 samples)** — JSON `eeg.detailed`.

| Quantity | Value |
|----------|------:|
| \(R_\mathrm{obs}\) mean ± std | 0.5891 ± 0.2454 |
| \(R_\mathrm{sim}\) mean ± std | 0.9876 ± 0.0392 |
| PLV off-diag (observed) | 0.2404 |
| PLV off-diag (simulated) | 0.9867 |
| CPE | **1.6230 rad (92.99°)** |
| Approx. \(\hat f\) (Hz) TP9 / AF7 / AF8 / TP10 | 10.17 / 9.97 / 10.11 / 10.01 |

For the **same trial**, full-length metrics in the CSV are \(R_\mathrm{obs}=0.5626\) and PLV\(_\mathrm{obs}=0.1739\) (entire 15192 samples). The compare-window PLV (0.2404) is higher than the full-trial PLV; both are far below simulated PLV (0.9867).

**Figure 6.** Observed versus simulated \(\sin(\theta)\) for four channels on the detailed segment (first 3000 samples).

![Figure 6: EEG waveforms](../output/fig_eeg_detailed_waveforms.png)

**Figure 7.** Order parameter on the detailed segment: observed \(R(t)\) fluctuates; simulated \(R(t)\) remains near 1.

![Figure 7: EEG order parameter](../output/fig_eeg_detailed_order_parameter.png)

**Figure 8.** Phase differences from TP9: observed (top) versus constant-parameter simulation (bottom).

![Figure 8: EEG phase differences](../output/fig_eeg_detailed_phase_diff.png)

**Figure 9.** PLV matrices on the comparison window: observed (left) versus simulated (right).

![Figure 9: EEG PLV](../output/fig_eeg_detailed_plv.png)

---

## 5. Discussion

### 5.1 What the constant-parameter model does and does not do

**Treasury.** Peak–trough phases are highly synchronized across the curve (\(R_\mathrm{obs}\approx 0.83\)). Re-simulation preserves a high mean \(R\) and even higher mean PLV, which can look “successful” if one only inspects summary sync. CPE \(\approx 63^\circ\) falsifies trajectory fidelity: the model is not a pathwise generator of the extracted yield phases. Forward rate cartoons (Figure 4) are reconstructions from phase and historical amplitudes; they are not forecasts.

**EEG.** Mean CPE near \(90^\circ\) across 23 segments is decisive: **phase paths are not matched**. Simultaneously, mean \(R_\mathrm{sim}\) (0.90) exceeds mean \(R_\mathrm{obs}\) (0.56), and detailed PLV jumps from 0.24 (data, compare window) to 0.99 (simulation). With similar \(\omega_i\) near 10 Hz and nonnegative couplings built from PLV, the ODE tends toward a more locked state than the nonstationary recordings exhibit. Thus, for EEG under this parameterization, the model fails **both** trajectory matching and faithful reproduction of moderate empirical synchrony—it over-synchronizes.

These outcomes jointly support the paper’s primary claim: **evaluation must separate synchronization statistics from trajectories**, and honesty about mismatch is the result.

### 5.2 Cross-domain comparison

| Feature | Treasury | EEG |
|---------|----------|-----|
| Time scale | days–years | milliseconds–seconds |
| Mean \(R_\mathrm{obs}\) | 0.83 | 0.56 |
| Mean CPE | 62.65° | 89.39° |
| Sim vs obs sync | mildly elevated PLV/\(R\) | strongly elevated \(R\), PLV |
| Path recovery | no | no |

---

## 6. Limitations

1. **Phase definition for yields** maps rates into \([-\pi/2,\pi/2]\) via peaks and troughs; this is an analytic construction, not a unique physical phase.  
2. **EEG phases are pre-extracted**; filter order, Hilbert details, and artifact rejection are outside this repository.  
3. **Constant parameters** cannot capture crises, policy regimes, or task-related nonstationarity.  
4. **Coupling scales** (`COUPLING_SCALE=0.01`, `EEG_PLV_SCALE=0.05`) are fixed design choices; no formal likelihood or cross-validated scale selection was performed.  
5. **No out-of-sample** holdout evaluation for yields or EEG.  
6. **Four electrodes / four subjects** limit neural generality.  
7. **Forward yield figure** is illustrative only.  
8. **Numerical environment:** floating-point results may differ slightly across SciPy/NumPy versions and platforms.

---

## 7. Conclusion

We implemented a local modified Kuramoto pipeline for Treasury yield phases and EEG alpha phases, with explicit circular metrics and archived numerical outputs. The results show:

- Treasury: strong observed synchrony (\(R_\mathrm{obs}=0.8348\pm 0.1469\)) but **CPE \(=62.65^\circ\)** under constant-parameter re-simulation.  
- EEG: **mean CPE \(\approx 89.4^\circ\)** over 23 segments, with **over-synchronization** in simulation (\(R_\mathrm{sim}=0.90\) vs \(R_\mathrm{obs}=0.56\)).  
- Detailed neural case: CPE \(=92.99^\circ\); PLV 0.24 (data) vs 0.99 (sim) on the comparison window.

**The constant-parameter modified Kuramoto model is not a faithful trajectory model for either domain under this protocol.** Bulk synchronization statistics can remain high (especially for yields) while paths diverge; for EEG, even bulk synchrony is distorted upward. Reporting that gap is the central contribution of this analysis.

Future work includes time-varying \(K(t)\), Bayesian hierarchical \(\omega\), multi-band EEG, formal scale calibration targeting observed mean \(R\), and proper score-based comparison against reduced-form term-structure and neural mass baselines.

---

## References

[1] Y. Kuramoto, *Chemical Oscillations, Waves, and Turbulence*. Springer, 1984.

[2] J. A. Acebrón, L. L. Bonilla, C. J. Pérez Vicente, F. Ritort, and R. Spigler, “The Kuramoto model: A simple paradigm for synchronization phenomena,” *Reviews of Modern Physics*, vol. 77, pp. 137–185, 2005.

[3] U.S. Department of the Treasury, “Daily Treasury Par Yield Curve Rates,”  
https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rate-archives (data file: `rates_data.csv`).

[4] J. J. Bird, “EEG Brainwave Dataset: Mental State,” Kaggle,  
https://www.kaggle.com/datasets/birdy654/eeg-brainwave-dataset-mental-state (phase exports: `subject{a–d}_alpha_phase.csv`).

[5] P. Virtanen et al., “SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python,” *Nature Methods*, vol. 17, pp. 261–272, 2020.

[6] F. Varela, J.-P. Lachaux, E. Rodriguez, and J. Martinerie, “The brainweb: Phase synchronization and large-scale integration,” *Nature Reviews Neuroscience*, vol. 2, pp. 229–239, 2001.

[7] J.-P. Lachaux, E. Rodriguez, J. Martinerie, and F. J. Varela, “Measuring phase synchrony in brain signals,” *Human Brain Mapping*, vol. 8, pp. 194–208, 1999.

---

## Figure caption list

| Fig. | File | Caption |
|------|------|---------|
| 1 | `fig_treasury_rate_vs_phase.png` | Observed yields vs peak–trough phases (selected maturities). |
| 2 | `fig_treasury_K_delta.png` | Treasury \(K_{ij}\) and \(\delta_{ij}\) matrices. |
| 3 | `fig_treasury_order_parameter.png` | \(R(t)\) observed vs historical re-simulation. |
| 4 | `fig_treasury_forward_rates.png` | Illustrative forward rate reconstruction (not a forecast). |
| 5 | `fig_eeg_sweep_summary.png` | Sweep heatmaps of mean \(R_\mathrm{obs}\) and CPE by subject×state. |
| 6 | `fig_eeg_detailed_waveforms.png` | Detailed segment \(\sin\theta\): observed vs simulated. |
| 7 | `fig_eeg_detailed_order_parameter.png` | Detailed segment \(R(t)\). |
| 8 | `fig_eeg_detailed_phase_diff.png` | Phase differences from TP9, obs vs sim. |
| 9 | `fig_eeg_detailed_plv.png` | Detailed PLV matrices, obs vs sim. |

---

## Reproducibility

```text
python kuramoto_model.py
```

Artifacts land in `output/`. Optional HTML/PDF from the R Markdown twin:

```text
Rscript -e "rmarkdown::render('paper/Kuramoto_Oscillator_Model.Rmd')"
```

**Author and copyright:** Samay Suratwala. Copyright (c) 2026 Samay Suratwala. License: MIT.
