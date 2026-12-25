# Kuramoto Oscillator Model v2 — Technical Research Report

**Author (v2 Refactor & Audit):** Samay Suratwala  
**Original MATH 383L Team (Spring 2026, UNC Chapel Hill):** Adithiya Kumaran, Henry Salkever, Jeremy Kim, Samay Suratwala  
**Date:** December 25, 2026  

## 1. Governing Equation & Sign Convention

We model $N$ coupled phase oscillators with attractive coupling for $c_{ij} = K_{ij}\cos(\delta_{ij}) > 0$ using the exact verified phase-delay convention:

$$\frac{d\theta_i}{dt} = \omega_i - \sum_{j \neq i} K_{ij}\sin(\theta_i - \theta_j - \delta_{ij}) = \omega_i + \sum_{j \neq i}\left[c_{ij}\sin(\theta_j - \theta_i) + s_{ij}\cos(\theta_j - \theta_i)\right]$$

where $K_{ij} = \sqrt{c_{ij}^2 + s_{ij}^2} \ge 0$ and $\delta_{ij} = \operatorname{atan2}(s_{ij}, c_{ij})$. At $\theta_i - \theta_j = \delta_{ij}$, the coupling term vanishes identically, ensuring $\delta_{ij}$ is the true equilibrium phase lead of oscillator $i$ over $j$. Expanding via the angle-difference identity transforms nonlinear ODE system identification into an exact linear Ridge regression problem over wrap-safe central circular phase velocities $\dot{\theta}_i$, with zero penalty on the natural frequency intercept $\omega_i$ and $L_2$ penalty $\lambda T$ on $(c_{ij}, s_{ij})$.

## 2. Causal Full-Circle Phase Extraction

For U.S. Treasury par yields (`3 mo` to `30 yr`, `2008-01-02` to `2026-12-24`, `4,745` trading days), we eliminate v1's 90-day centered look-ahead and bounded half-circle `[-π/2, +π/2]` sawtooth by constructing a strictly causal state-space phase:

- Cycle proxy: $x_i(t) = \operatorname{EMA}_{20}(y_i) - \operatorname{EMA}_{126}(y_i)$
- Smoothed velocity: $v_i(t) = \operatorname{EMA}_{20}(\Delta x_i)$
- Trailing 252-day z-scores: $z_x(t), z_v(t)$ (`min_periods=126`)
- Full-circle phase: $\theta_i(t) = \operatorname{atan2}(-z_v(t), z_x(t)) \in [-\pi, \pi)$

Unit test `test_causal_yield_phase_zero_lookahead` verifies that appending arbitrary future yield shocks leaves all prior phases bit-identical.

## 3. Empirical Results & Null Hypothesis Testing

### 3.1 U.S. Treasury Yield Curve (Train: `2008–2018`, Test: `2019–2026`)
Inner 70/30 cross-validation inside `TRAIN` selected $\lambda = 1.0$ (validation 1Y CPE `61.06°`, vs `71.74°` at `1e-4`).

- **Bulk synchronization IS reproduced:** Over the first out-of-sample trading year (`2019`, `252` trading days), observed mean order parameter is $R_{\text{obs}} = 0.9267$ (`PLV = 0.9115`). The coupled Ridge-ID Kuramoto model sustains $R_{\text{sim}} = 0.9326$ (`PLV = 0.9471`), whereas setting $K = 0$ collapses synchronization to $0.5005$ (`PLV = 0.6286`). Relative to `500` circular-shift surrogates preserving every tenor's marginal autocorrelation ($R_{\text{null}} = 0.2846 \pm 0.0368$, $p_{95} = 0.3514$), observed coupling rejects independence at $p = 0.0020$.
- **Pointwise phase forecasting does NOT beat persistence:** At 1Y OOS, Kuramoto CPE is `100.96°` vs uncoupled `76.26°`, persistence `61.69°`, and uniform $S^1$ null `90.00°`. Over the full `1,996`-day test horizon (`2019–2026`), all three converge near the random circle baseline (`93.87°`, `92.04°`, `94.95°`). Mean in-sample velocity $R^2$ is `0.0055`, reflecting the stochastic, shock-driven nature of daily rate moves.
- **Zero-delay sensitivity:** Enforcing $\delta_{ij} = 0$ (refitting $\omega_i$ without cosine terms) yields $R_{\text{sim}} = 0.9083$ vs uncoupled `0.8407` and CPE `96.76°` vs `93.35°`.
- **Time-varying regimes:** A causal 504-day rolling window reveals mean $K_{ij}$ peaking at `0.00601 rad/day` on **`2015-01-23`** (during low-rate flattening / policy divergence when rolling $R_{\text{obs}}$ dipped toward `0.5336`), then compressing near `0.00171` during coordinated rate cycles.

### 3.2 Alpha-Band EEG (`23` Segments, `fs = 250 Hz`)
Splitting each segment chronologically 50/50 and evaluating over a matched `1,000`-sample window yields mean $\bar{f} = 10.00\text{ Hz}$ (exact alpha-band center), velocity $R^2 = 0.0094$, and mean $K_{ij} = 0.00499$. Eliminating v1's arbitrary `PLV × 0.05` over-coupling removes the `0.9012` artificial lock-in: `R_sim = 0.5293` now closely tracks `R_obs = 0.5613` (vs uncoupled `0.4251` and finite-$N=4$ uniform null `0.4497`), with **`73.9%` of segments beating circular-shift surrogates at $p < 0.05$**. State averages show highest observed synchronization during `relaxed` (`0.5928`) relative to `concentrating` (`0.5513`) and `neutral` (`0.5386`). Pointwise OOS CPE edges below the `90°` null (`87.07°` Kuramoto vs `87.80°` uncoupled vs `90.04°` persistence).

## 4. Limitations

1. Daily Treasury phase velocities are dominated by unmodeled macro shocks (`R² ≈ 0.0055`); deterministic phase oscillators model collective **synchronization structure**, not yield-level forecasts.
2. Pre-extracted EEG alpha-phase CSVs lack the original raw-voltage Butterworth/Hilbert preprocessing script in the archived course directory.
3. Constant pairwise $K_{ij}, \delta_{ij}$ parameters over `2008–2018` cannot capture structural shifts such as the 2020–2023 tightening shock, motivating regime-switching or stochastic Kuramoto extensions.
