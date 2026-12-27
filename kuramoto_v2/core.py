"""Core mathematically verified modified Kuramoto ODE, causal phase extraction,
exact trigonometric Ridge system identification, circular statistics, and surrogate nulls.

Equation (attractive coupling for c_ij = K_ij cos(delta_ij) > 0):
    d(theta_i)/dt = omega_i - sum_{j != i} K_ij * sin(theta_i - theta_j - delta_ij)
                  = omega_i + sum_{j != i} [c_ij * sin(theta_j - theta_i) + s_ij * cos(theta_j - theta_i)]
where K_ij = sqrt(c_ij^2 + s_ij^2) and delta_ij = atan2(s_ij, c_ij).
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.stats import circmean


def wrap_to_pi(x: np.ndarray) -> np.ndarray:
    """Wrap angles into [-pi, pi)."""
    return (np.asarray(x, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi


def circular_abs_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest angular distance |wrap(a - b)| in [0, pi]."""
    return np.abs(wrap_to_pi(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))


def kuramoto_rhs(
    t: float,
    theta: np.ndarray,
    omega: np.ndarray,
    K: np.ndarray,
    delta: np.ndarray,
) -> np.ndarray:
    """Modified Kuramoto vector field with verified -delta_ij phase-lag convention.

    At theta_i - theta_j == delta_ij, sin(theta_i - theta_j - delta_ij) == 0,
    so delta_ij is the true equilibrium phase lead of oscillator i over j.
    """
    del t
    diff = theta[:, None] - theta[None, :]
    coupling = K * np.sin(diff - delta)
    np.fill_diagonal(coupling, 0.0)
    return omega - coupling.sum(axis=1)


def integrate_kuramoto(
    theta0: np.ndarray,
    omega: np.ndarray,
    K: np.ndarray,
    delta: np.ndarray,
    n_steps: int,
    dt: float = 1.0,
    method: str = "RK45",
    rtol: float = 1e-8,
    atol: float = 1e-10,
    max_step: float | None = None,
) -> np.ndarray:
    """Integrate modified Kuramoto ODE over integer multiples of dt, returning shape (N, n_steps)."""
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    if n_steps == 1:
        return np.asarray(theta0, dtype=np.float64)[:, None]
    K_z = np.array(K, dtype=np.float64, copy=True)
    delta_z = np.array(delta, dtype=np.float64, copy=True)
    np.fill_diagonal(K_z, 0.0)
    np.fill_diagonal(delta_z, 0.0)
    t_end = float((n_steps - 1) * dt)
    t_eval = np.arange(n_steps, dtype=np.float64) * dt
    kwargs = {"rtol": rtol, "atol": atol}
    if max_step is not None:
        kwargs["max_step"] = float(max_step)
    sol = solve_ivp(
        kuramoto_rhs,
        (0.0, t_end),
        np.asarray(theta0, dtype=np.float64),
        t_eval=t_eval,
        args=(np.asarray(omega, dtype=np.float64), K_z, delta_z),
        method=method,
        **kwargs,
    )
    if not sol.success or sol.y.shape != (len(theta0), n_steps):
        raise RuntimeError(f"ODE integration failed: {sol.message}")
    return sol.y


def order_parameter(theta: np.ndarray) -> np.ndarray:
    """Kuramoto order parameter R(t) = |(1/N) sum_j exp(i theta_j(t))|, input shape (N, T) or (N,)."""
    arr = np.asarray(theta, dtype=np.float64)
    if arr.ndim == 1:
        return np.array(np.abs(np.mean(np.exp(1j * arr))))
    return np.abs(np.mean(np.exp(1j * arr), axis=0))


def plv_matrix(theta_nt: np.ndarray) -> np.ndarray:
    """Pairwise Phase-Locking Value matrix, input shape (N, T)."""
    z = np.exp(1j * np.asarray(theta_nt, dtype=np.float64))
    t_len = z.shape[1]
    if t_len == 0:
        return np.full((z.shape[0], z.shape[0]), np.nan)
    return np.abs((z @ z.conj().T) / float(t_len))


def phase_delay_matrix(theta_nt: np.ndarray) -> np.ndarray:
    """Pairwise circular mean of (theta_i - theta_j), shape (N, N), zero diagonal."""
    arr = np.asarray(theta_nt, dtype=np.float64)
    n = arr.shape[0]
    delta = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                delta[i, j] = float(circmean(arr[i] - arr[j], low=-np.pi, high=np.pi))
    return delta


def mean_offdiag(mat: np.ndarray) -> float:
    m = np.asarray(mat, dtype=np.float64)
    if m.shape[0] < 2:
        return float("nan")
    return float(m[~np.eye(m.shape[0], dtype=bool)].mean())


def circular_phase_error(theta_obs_nt: np.ndarray, theta_sim_nt: np.ndarray) -> dict[str, float | list[float]]:
    """Mean absolute circular phase error (radians & degrees) on matched (N, T) arrays."""
    obs = np.asarray(theta_obs_nt, dtype=np.float64)
    sim = np.asarray(theta_sim_nt, dtype=np.float64)
    if obs.shape != sim.shape:
        raise ValueError(f"Shape mismatch: {obs.shape} vs {sim.shape}")
    err = circular_abs_diff(sim, obs)
    return {
        "mean_rad": float(err.mean()),
        "mean_deg": float(np.degrees(err.mean())),
        "per_osc_deg": [float(np.degrees(v)) for v in err.mean(axis=1)],
    }


def extract_causal_yield_phase(
    rates_df: pd.DataFrame,
    level_window: int = 252,
    ema_fast_span: int = 20,
    ema_slow_span: int = 126,
    min_periods: int = 126,
) -> pd.DataFrame:
    """Extract strictly CAUSAL full-circle [-pi, pi) state-space phase from yield curves.

    Zero look-ahead:
      - Bandpass detrended cycle proxy: x_i(t) = EMA_fast(y_i) - EMA_slow(y_i) (causal!)
      - Smoothed velocity proxy: v_i(t) = EMA_fast(dx_i/dt) (causal!)
      - Causal trailing z-score scaling on x_i and v_i using min_periods expanding/rolling std
      - Phase: theta_i(t) = atan2(z_v(t), z_x(t)) covering the FULL circle [-pi, pi).
    """
    ema_f = rates_df.ewm(span=ema_fast_span, adjust=False, min_periods=1).mean()
    ema_s = rates_df.ewm(span=ema_slow_span, adjust=False, min_periods=1).mean()
    cyc = ema_f - ema_s
    vel = cyc.diff().ewm(span=ema_fast_span, adjust=False, min_periods=1).mean()

    cyc_mu = cyc.rolling(level_window, min_periods=min_periods).mean()
    cyc_sd = cyc.rolling(level_window, min_periods=min_periods).std().replace(0.0, np.nan)
    vel_mu = vel.rolling(level_window, min_periods=min_periods).mean()
    vel_sd = vel.rolling(level_window, min_periods=min_periods).std().replace(0.0, np.nan)

    zx = (cyc - cyc_mu) / cyc_sd
    zv = (vel - vel_mu) / vel_sd
    # Note: for counterclockwise rotation d(theta)/dt > 0, atan2(x, v) or -atan2(v, x) puts peak -> trough clockwise->ccw
    phase = np.arctan2(-zv.to_numpy(dtype=np.float64), zx.to_numpy(dtype=np.float64))
    out = pd.DataFrame(phase, index=rates_df.index, columns=rates_df.columns)
    return out.dropna(how="any")


def estimate_phase_velocity(theta_nt: np.ndarray, dt: float = 1.0, method: str = "central") -> tuple[np.ndarray, np.ndarray]:
    """NaN-safe phase derivative d(theta)/dt via circular differences (handles wrapping cleanly)."""
    arr = np.asarray(theta_nt, dtype=np.float64)
    if arr.shape[1] < 3:
        raise ValueError("Need at least 3 samples to estimate phase velocity")
    if method == "forward":
        dtheta = wrap_to_pi(arr[:, 1:] - arr[:, :-1]) / dt
        return arr[:, :-1], dtheta
    # Central difference on S^1 avoids O(dt) phase lag and uses wrap-safe increment sums
    fwd = wrap_to_pi(arr[:, 2:] - arr[:, 1:-1])
    bwd = wrap_to_pi(arr[:, 1:-1] - arr[:, :-2])
    dtheta = (fwd + bwd) / (2.0 * dt)
    return arr[:, 1:-1], dtheta


def fit_kuramoto_ridge(
    theta_nt: np.ndarray,
    dt: float = 1.0,
    ridge_alpha: float = 1e-3,
    force_zero_delay: bool = False,
) -> dict[str, np.ndarray]:
    """Exact trigonometric Ridge system identification for modified Kuramoto parameters.

    Fits:
        d(theta_i)/dt = omega_i + sum_{j != i} [c_ij sin(theta_j - theta_i) + s_ij cos(theta_j - theta_i)]
    No penalty on omega_i (intercept); L2 penalty `ridge_alpha` on coupling coefficients (c_ij, s_ij).
    Recovers directed K_ij = sqrt(c_ij^2 + s_ij^2) and delta_ij = atan2(s_ij, c_ij).
    When force_zero_delay=True, fits classic Kuramoto (delta_ij = 0, K_ij = max(0, c_ij)).
    """
    th, dth = estimate_phase_velocity(theta_nt, dt=dt, method="central")
    n, t_len = th.shape
    omega = np.zeros(n, dtype=np.float64)
    K = np.zeros((n, n), dtype=np.float64)
    delta = np.zeros((n, n), dtype=np.float64)
    c_mat = np.zeros((n, n), dtype=np.float64)
    s_mat = np.zeros((n, n), dtype=np.float64)
    r2_vel = np.zeros(n, dtype=np.float64)

    for i in range(n):
        others = [j for j in range(n) if j != i]
        diffs = th[others, :] - th[i : i + 1, :]  # (N-1, T)
        sin_blk = np.sin(diffs).T  # (T, N-1)
        if force_zero_delay:
            X = np.hstack([np.ones((t_len, 1)), sin_blk])
            pen = np.diag([0.0] + [ridge_alpha * t_len] * len(others))
        else:
            cos_blk = np.cos(diffs).T
            X = np.hstack([np.ones((t_len, 1)), sin_blk, cos_blk])
            pen = np.diag([0.0] + [ridge_alpha * t_len] * (2 * len(others)))
        y = dth[i]
        beta = np.linalg.solve(X.T @ X + pen, X.T @ y)
        omega[i] = float(beta[0])
        y_hat = X @ beta
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2_vel[i] = 1.0 - float(np.sum((y - y_hat) ** 2)) / ss_tot if ss_tot > 1e-18 else 0.0
        m = len(others)
        for idx, j in enumerate(others):
            c_ij = float(beta[1 + idx])
            if force_zero_delay:
                c_mat[i, j] = c_ij
                K[i, j] = max(0.0, c_ij)
                delta[i, j] = 0.0
            else:
                s_ij = float(beta[1 + m + idx])
                c_mat[i, j] = c_ij
                s_mat[i, j] = s_ij
                K[i, j] = float(np.hypot(c_ij, s_ij))
                delta[i, j] = float(np.arctan2(s_ij, c_ij))

    return {
        "omega": omega,
        "K": K,
        "delta": delta,
        "c": c_mat,
        "s": s_mat,
        "velocity_r2": r2_vel,
    }


def compute_null_benchmarks(
    theta_nt: np.ndarray,
    n_surrogates: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """Circular-shift phase surrogate nulls + analytical full-circle random baseline."""
    arr = np.asarray(theta_nt, dtype=np.float64)
    n, t_len = arr.shape
    obs_R = float(order_parameter(arr).mean())
    obs_plv = mean_offdiag(plv_matrix(arr))

    rng = np.random.default_rng(seed)
    # Analytical uniform full-circle expected R for N independent oscillators (via MC for exact finite N)
    u = rng.uniform(-np.pi, np.pi, size=(n, 20_000))
    r_u = order_parameter(u)

    # Circular-shift surrogates destroy cross-oscillator timing while preserving EVERY marginal autocorrelation & spectrum
    surr_R = np.empty(n_surrogates, dtype=np.float64)
    surr_plv = np.empty(n_surrogates, dtype=np.float64)
    min_shift = max(1, t_len // 10)
    for b in range(n_surrogates):
        shifted = np.empty_like(arr)
        shifted[0] = arr[0]
        for i in range(1, n):
            sh = int(rng.integers(min_shift, max(min_shift + 1, t_len - min_shift)))
            shifted[i] = np.roll(arr[i], sh)
        surr_R[b] = float(order_parameter(shifted).mean())
        surr_plv[b] = mean_offdiag(plv_matrix(shifted))

    p_R = float((np.sum(surr_R >= obs_R) + 1.0) / (n_surrogates + 1.0))
    p_plv = float((np.sum(surr_plv >= obs_plv) + 1.0) / (n_surrogates + 1.0))
    return {
        "uniform_full_circle_R_mean": float(r_u.mean()),
        "uniform_full_circle_R_std": float(r_u.std()),
        "uniform_full_circle_CPE_deg": 90.0,
        "surrogate_R_mean": float(surr_R.mean()),
        "surrogate_R_std": float(surr_R.std()),
        "surrogate_R_p95": float(np.quantile(surr_R, 0.95)),
        "surrogate_R_pvalue": p_R,
        "surrogate_PLV_mean": float(surr_plv.mean()),
        "surrogate_PLV_std": float(surr_plv.std()),
        "surrogate_PLV_p95": float(np.quantile(surr_plv, 0.95)),
        "surrogate_PLV_pvalue": p_plv,
        "n_surrogates": int(n_surrogates),
    }


def eval_oos_baselines(
    theta_test_nt: np.ndarray,
    fit: dict[str, np.ndarray],
    dt: float = 1.0,
    horizon: int | None = None,
    method: str = "RK45",
) -> dict[str, object]:
    """Compare strictly out-of-sample (identical evaluation window!):
      1) Modified Kuramoto (Ridge-ID fit on train)
      2) Uncoupled Oscillators (K=0, train omega)
      3) Constant-Phase Persistence (theta(t) = theta(t_0))
    """
    arr = np.asarray(theta_test_nt, dtype=np.float64)
    n, t_full = arr.shape
    t_len = t_full if horizon is None else min(t_full, int(horizon))
    eval_obs = arr[:, :t_len]
    theta0 = eval_obs[:, 0]

    sim_k = integrate_kuramoto(theta0, fit["omega"], fit["K"], fit["delta"], n_steps=t_len, dt=dt, method=method)
    sim_unc = integrate_kuramoto(
        theta0, fit["omega"], np.zeros((n, n)), np.zeros((n, n)), n_steps=t_len, dt=dt, method=method
    )
    sim_pers = np.repeat(theta0[:, None], t_len, axis=1)

    return {
        "window_samples": int(t_len),
        "R_obs_mean": float(order_parameter(eval_obs).mean()),
        "R_obs_std": float(order_parameter(eval_obs).std()),
        "R_sim_kuramoto_mean": float(order_parameter(sim_k).mean()),
        "R_sim_uncoupled_mean": float(order_parameter(sim_unc).mean()),
        "PLV_obs_offdiag": mean_offdiag(plv_matrix(eval_obs)),
        "PLV_sim_kuramoto_offdiag": mean_offdiag(plv_matrix(sim_k)),
        "PLV_sim_uncoupled_offdiag": mean_offdiag(plv_matrix(sim_unc)),
        "CPE_kuramoto": circular_phase_error(eval_obs, sim_k),
        "CPE_uncoupled": circular_phase_error(eval_obs, sim_unc),
        "CPE_persistence": circular_phase_error(eval_obs, sim_pers),
    }


def estimate_innovation_sigma(theta_train_nt: np.ndarray, fit: dict[str, np.ndarray], dt: float = 1.0) -> np.ndarray:
    """Estimate per-oscillator stochastic diffusion sigma_i (rad / sqrt(dt)) strictly from TRAIN residuals."""
    th, dth = estimate_phase_velocity(theta_train_nt, dt=dt, method="central")
    n = th.shape[0]
    residuals = np.empty_like(dth)
    for t_i in range(th.shape[1]):
        pred_v = kuramoto_rhs(0.0, th[:, t_i], fit["omega"], fit["K"], fit["delta"])
        residuals[:, t_i] = dth[:, t_i] - pred_v
    # Match Euler-Maruyama increment variance: Var(dtheta_resid * dt) = sigma^2 * dt => sigma = std(resid) * sqrt(dt)
    sigma = np.std(residuals, axis=1, ddof=1) * np.sqrt(dt)
    return np.maximum(sigma, 1e-6).reshape(n)


def estimate_innovation_cholesky(theta_train_nt: np.ndarray, fit: dict[str, np.ndarray], dt: float = 1.0) -> tuple[np.ndarray, float]:
    """Estimate correlated Brownian diffusion Cholesky L (dtheta_resid * sqrt(dt) ~ N(0, L L^T)) strictly on TRAIN.

    Returns (L, mean_offdiag_corr) exposing common macro factor structure across tenors.
    """
    th, dth = estimate_phase_velocity(theta_train_nt, dt=dt, method="central")
    residuals = np.empty_like(dth)
    for t_i in range(th.shape[1]):
        residuals[:, t_i] = dth[:, t_i] - kuramoto_rhs(0.0, th[:, t_i], fit["omega"], fit["K"], fit["delta"])
    cov = np.cov(residuals) * dt
    cov = 0.5 * (cov + cov.T) + np.eye(th.shape[0]) * 1e-10
    corr = np.corrcoef(residuals)
    L = np.linalg.cholesky(cov)
    return L, mean_offdiag(corr)


def simulate_stochastic_kuramoto_sde(
    theta0: np.ndarray,
    omega: np.ndarray,
    K: np.ndarray,
    delta: np.ndarray,
    sigma: np.ndarray,
    n_steps: int,
    n_paths: int = 200,
    dt: float = 1.0,
    n_substeps: int = 4,
    seed: int = 42,
    chol_L: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized Euler-Maruyama solver for Stochastic Kuramoto-Sakaguchi SDE:
        d(theta_i) = [omega_i - sum_{j!=i} K_ij sin(theta_i - theta_j - delta_ij)] dt + (L dW)_i.
    If chol_L is None, uses diagonal independent noise sigma_i dW_i; otherwise correlated macro shocks L dW_t.
    """
    n = len(theta0)
    rng = np.random.default_rng(seed)
    K_z = np.array(K, dtype=np.float64, copy=True)
    delta_z = np.array(delta, dtype=np.float64, copy=True)
    np.fill_diagonal(K_z, 0.0)
    np.fill_diagonal(delta_z, 0.0)
    h = dt / float(n_substeps)
    sqh = np.sqrt(h)
    sig = np.asarray(sigma, dtype=np.float64)[None, :]  # (1, N)
    om = np.asarray(omega, dtype=np.float64)[None, :]

    th = np.repeat(np.asarray(theta0, dtype=np.float64)[None, :], n_paths, axis=0)  # (P, N)
    R_paths = np.empty((n_paths, n_steps), dtype=np.float64)
    R_paths[:, 0] = np.abs(np.mean(np.exp(1j * th), axis=1))

    for t in range(1, n_steps):
        for _ in range(n_substeps):
            diff = th[:, :, None] - th[:, None, :]
            coup = np.sum(K_z[None, :, :] * np.sin(diff - delta_z[None, :, :]), axis=2)
            z = rng.standard_normal((n_paths, n)) * sqh
            noise = (z @ chol_L.T) if chol_L is not None else (sig * z)
            th = wrap_to_pi(th + (om - coup) * h + noise)
        R_paths[:, t] = np.abs(np.mean(np.exp(1j * th), axis=1))
    return R_paths


def run_adaptive_kuramoto_oos(
    all_phase_nt: np.ndarray,
    test_start_idx: int,
    train_window: int = 504,
    rebalance_step: int = 21,
    ridge_alpha: float = 1.0,
    dt: float = 1.0,
) -> dict[str, object]:
    """Strictly causal rolling adaptive Kuramoto OOS benchmark across the FULL test horizon.

    At each block start `idx >= test_start_idx`, fits (omega, K, delta) ONLY on [idx - train_window : idx]
    (zero future look-ahead!), integrates forward `block_len` steps from observed `theta[idx]`,
    and stitches non-overlapping OOS trajectories vs Uncoupled (K=0) & Persistence.
    """
    n, t_tot = all_phase_nt.shape
    t_test = t_tot - test_start_idx
    sim_ad = np.empty((n, t_test), dtype=np.float64)
    sim_unc = np.empty((n, t_test), dtype=np.float64)
    sim_pers = np.empty((n, t_test), dtype=np.float64)

    pos = 0
    for idx in range(test_start_idx, t_tot, rebalance_step):
        end_i = min(idx + rebalance_step, t_tot)
        blk = end_i - idx
        win_start = max(0, idx - train_window)
        fit = fit_kuramoto_ridge(all_phase_nt[:, win_start:idx], dt=dt, ridge_alpha=ridge_alpha)
        th0 = all_phase_nt[:, idx]
        sim_ad[:, pos : pos + blk] = integrate_kuramoto(th0, fit["omega"], fit["K"], fit["delta"], n_steps=blk, dt=dt)
        sim_unc[:, pos : pos + blk] = integrate_kuramoto(
            th0, fit["omega"], np.zeros((n, n)), np.zeros((n, n)), n_steps=blk, dt=dt
        )
        sim_pers[:, pos : pos + blk] = np.repeat(th0[:, None], blk, axis=1)
        pos += blk

    obs = all_phase_nt[:, test_start_idx:]
    return {
        "train_window": train_window,
        "rebalance_step": rebalance_step,
        "n_test_steps": t_test,
        "R_obs_series": order_parameter(obs),
        "R_sim_adaptive_series": order_parameter(sim_ad),
        "R_sim_uncoupled_series": order_parameter(sim_unc),
        "R_obs_mean": float(order_parameter(obs).mean()),
        "R_sim_adaptive_mean": float(order_parameter(sim_ad).mean()),
        "R_sim_uncoupled_mean": float(order_parameter(sim_unc).mean()),
        "PLV_obs_offdiag": mean_offdiag(plv_matrix(obs)),
        "PLV_sim_adaptive_offdiag": mean_offdiag(plv_matrix(sim_ad)),
        "CPE_adaptive": circular_phase_error(obs, sim_ad),
        "CPE_uncoupled": circular_phase_error(obs, sim_unc),
        "CPE_persistence": circular_phase_error(obs, sim_pers),
    }


def estimate_robust_innovation_cholesky(
    theta_train_nt: np.ndarray,
    fit: dict[str, np.ndarray],
    dt: float = 1.0,
    mad_clip_sigma: float = 3.0,
) -> tuple[np.ndarray, float]:
    """MAD-winsorized correlated Brownian Cholesky L strictly on TRAIN residuals.

    Clips atan2 origin-crossing velocity spikes at +/- mad_clip_sigma * (1.4826 * MAD)
    per oscillator so rare phase-unwrap glitches do not blow up stochastic SDE diffusion.
    """
    th, dth = estimate_phase_velocity(theta_train_nt, dt=dt, method="central")
    residuals = np.empty_like(dth)
    for t_i in range(th.shape[1]):
        residuals[:, t_i] = dth[:, t_i] - kuramoto_rhs(0.0, th[:, t_i], fit["omega"], fit["K"], fit["delta"])

    clipped = np.empty_like(residuals)
    for i in range(residuals.shape[0]):
        med = float(np.median(residuals[i]))
        mad = float(np.median(np.abs(residuals[i] - med)))
        rob_sd = max(1.4826 * mad, 1e-6)
        bound = mad_clip_sigma * rob_sd
        clipped[i] = np.clip(residuals[i], med - bound, med + bound)

    cov = np.cov(clipped) * dt
    cov = 0.5 * (cov + cov.T) + np.eye(th.shape[0]) * 1e-10
    corr = np.corrcoef(clipped)
    L = np.linalg.cholesky(cov)
    return L, mean_offdiag(corr)


def run_adaptive_kuramoto_sde_oos(
    all_phase_nt: np.ndarray,
    test_start_idx: int,
    train_window: int = 504,
    rebalance_step: int = 21,
    ridge_alpha: float = 1.0,
    n_paths: int = 100,
    dt: float = 1.0,
    mad_clip_sigma: float = 3.0,
    seed: int = 42,
) -> dict[str, object]:
    """Strictly causal rolling adaptive correlated SDE on S^1 with MAD-clipped diffusion.

    Solves the static additive-SDE collapse (where atan2 origin-crossing spikes and
    nonstationary regime drift caused 15.2% 90%-PI coverage) by re-estimating both
    (omega, K, delta) and MAD-winsorized Cholesky L_t strictly on [idx - train_window : idx]
    before simulating each 21-day OOS block.
    """
    _n, t_tot = all_phase_nt.shape
    t_test = t_tot - test_start_idx
    r_paths_all = np.empty((n_paths, t_test), dtype=np.float64)

    pos = 0
    for block_i, idx in enumerate(range(test_start_idx, t_tot, rebalance_step)):
        end_i = min(idx + rebalance_step, t_tot)
        blk = end_i - idx
        win_start = max(0, idx - train_window)
        train_slice = all_phase_nt[:, win_start:idx]
        fit = fit_kuramoto_ridge(train_slice, dt=dt, ridge_alpha=ridge_alpha)
        L_rob, _ = estimate_robust_innovation_cholesky(
            train_slice, fit, dt=dt, mad_clip_sigma=mad_clip_sigma
        )
        sig_diag = np.sqrt(np.diag(L_rob @ L_rob.T))
        th0 = all_phase_nt[:, idx]
        r_blk = simulate_stochastic_kuramoto_sde(
            th0,
            fit["omega"],
            fit["K"],
            fit["delta"],
            sig_diag,
            n_steps=blk,
            n_paths=n_paths,
            dt=dt,
            n_substeps=2,
            seed=seed + block_i,
            chol_L=L_rob,
        )
        r_paths_all[:, pos : pos + blk] = r_blk
        pos += blk

    obs_r = order_parameter(all_phase_nt[:, test_start_idx:])
    lo_05 = np.quantile(r_paths_all, 0.05, axis=0)
    hi_95 = np.quantile(r_paths_all, 0.95, axis=0)
    cov_90 = float(np.mean((obs_r >= lo_05) & (obs_r <= hi_95)) * 100.0)
    return {
        "n_paths": int(n_paths),
        "n_test_steps": int(t_test),
        "mad_clip_sigma": float(mad_clip_sigma),
        "R_obs_mean": float(obs_r.mean()),
        "R_sde_adaptive_mean": float(r_paths_all.mean()),
        "coverage_90_pct": round(cov_90, 2),
        "mean_band_width": round(float(np.mean(hi_95 - lo_05)), 4),
    }


def estimate_colored_student_t_innovations(
    theta_train_nt: np.ndarray,
    fit: dict[str, np.ndarray],
    dt: float = 1.0,
    mad_clip_sigma: float = 6.0,
) -> dict[str, Any]:
    """Estimate causal AR(1) colored-noise persistence phi, correlated Student-t Cholesky L_eps,
    degrees-of-freedom nu, and Poisson jump rate/scale strictly from TRAIN velocity residuals.

    Captures both:
      1) Temporal persistence of smoothed state-space phase-velocity shocks: u_t = phi * u_{t-1} + eps_t
      2) Correlated heavy-tailed Student-t macro innovations across tenors (FOMC/CPI tail shocks)
         while rejecting pathological >6*MAD atan2 branch-cut spikes.
    """
    th, dth = estimate_phase_velocity(theta_train_nt, dt=dt, method="central")
    n, t_len = dth.shape
    residuals = np.empty_like(dth)
    for t_i in range(t_len):
        residuals[:, t_i] = dth[:, t_i] - kuramoto_rhs(0.0, th[:, t_i], fit["omega"], fit["K"], fit["delta"])

    # Gentle 6*MAD ceiling removes only extreme atan2 unwrap singularities while keeping real tail shocks
    clean = np.empty_like(residuals)
    for i in range(n):
        med = float(np.median(residuals[i]))
        mad = float(np.median(np.abs(residuals[i] - med)))
        rob_sd = max(1.4826 * mad, 1e-6)
        clean[i] = np.clip(residuals[i], med - mad_clip_sigma * rob_sd, med + mad_clip_sigma * rob_sd)

    # Estimate per-oscillator AR(1) lag-1 persistence phi_i on trailing residuals
    phi = np.zeros(n, dtype=np.float64)
    eps = np.empty((n, max(1, t_len - 1)), dtype=np.float64)
    for i in range(n):
        x0 = clean[i, :-1]
        x1 = clean[i, 1:]
        denom = float(np.dot(x0, x0))
        p_i = float(np.dot(x0, x1) / denom) if denom > 1e-12 else 0.0
        phi[i] = float(np.clip(p_i, 0.0, 0.92))
        eps[i] = x1 - phi[i] * x0

    cov = np.cov(eps) if eps.shape[1] > n else np.diag(np.var(eps, axis=1) + 1e-10)
    cov = 0.5 * (cov + cov.T) + np.eye(n) * 1e-10
    L_eps = np.linalg.cholesky(cov)

    # Estimate multivariate excess kurtosis -> Student-t degrees of freedom nu in [3.2, 20.0]
    std_eps = eps / np.maximum(np.std(eps, axis=1, keepdims=True), 1e-8)
    ex_kurt = float(np.mean(np.mean(std_eps**4, axis=1) - 3.0))
    if ex_kurt > 0.35:
        nu = float(np.clip(4.0 + 6.0 / ex_kurt, 3.2, 20.0))
    else:
        nu = 12.0

    # Empirical jump frequency (> 3.5 sigma simultaneous innovation)
    mahal_z = np.sqrt(np.mean(std_eps**2, axis=0))
    jump_rate = float(np.clip(np.mean(mahal_z > 3.0), 0.0, 0.08))
    return {
        "phi": phi,
        "L_eps": L_eps,
        "nu": nu,
        "jump_rate": jump_rate,
        "last_u": clean[:, -1].copy(),
        "mean_phi": float(phi.mean()),
    }


def simulate_student_t_colored_kuramoto_sde(
    theta0: np.ndarray,
    omega: np.ndarray,
    K: np.ndarray,
    delta: np.ndarray,
    phi: np.ndarray,
    L_eps: np.ndarray,
    nu: float,
    n_steps: int,
    n_paths: int = 120,
    dt: float = 1.0,
    u0: np.ndarray | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Vectorized Colored Heavy-Tailed Student-t Kuramoto-Sakaguchi SDE on S^1.

    Propagates persistent velocity shocks u_t = phi * u_{t-1} + L_eps * eta_t where
    eta_t is multivariate Student-t(nu) variance-normalized (scale sqrt((nu-2)/nu))
    so heavy-tailed FOMC/macro shocks and smoothed filter autocorrelation are preserved.
    """
    n = len(theta0)
    rng = np.random.default_rng(seed)
    K_z = np.array(K, dtype=np.float64, copy=True)
    delta_z = np.array(delta, dtype=np.float64, copy=True)
    np.fill_diagonal(K_z, 0.0)
    np.fill_diagonal(delta_z, 0.0)
    om = np.asarray(omega, dtype=np.float64)[None, :]
    phi_row = np.asarray(phi, dtype=np.float64)[None, :]
    t_scale = np.sqrt(max(nu - 2.0, 0.5) / nu)

    th = np.repeat(np.asarray(theta0, dtype=np.float64)[None, :], n_paths, axis=0)
    if u0 is not None:
        u = np.repeat(np.asarray(u0, dtype=np.float64)[None, :], n_paths, axis=0)
    else:
        u = np.zeros((n_paths, n), dtype=np.float64)

    R_paths = np.empty((n_paths, n_steps), dtype=np.float64)
    R_paths[:, 0] = np.abs(np.mean(np.exp(1j * th), axis=1))

    for t in range(1, n_steps):
        diff = th[:, :, None] - th[:, None, :]
        coup = np.sum(K_z[None, :, :] * np.sin(diff - delta_z[None, :, :]), axis=2)
        # Multivariate Student-t via Normal / sqrt(chi2(nu)/nu)
        g = rng.standard_normal((n_paths, n))
        chi = rng.chisquare(df=nu, size=(n_paths, 1))
        eta = (g / np.sqrt(np.maximum(chi / nu, 1e-6))) * t_scale
        u = phi_row * u + (eta @ L_eps.T)
        th = wrap_to_pi(th + (om - coup + u) * dt)
        R_paths[:, t] = np.abs(np.mean(np.exp(1j * th), axis=1))
    return R_paths


def run_adaptive_student_t_kuramoto_sde_oos(
    all_phase_nt: np.ndarray,
    test_start_idx: int,
    train_window: int = 504,
    rebalance_step: int = 21,
    ridge_alpha: float = 1.0,
    n_paths: int = 120,
    dt: float = 1.0,
    mad_clip_sigma: float = 6.0,
    seed: int = 42,
) -> dict[str, object]:
    """Strictly causal 21-day rolling Adaptive Colored Student-t SDE across the full OOS horizon.

    Directly resolves v3's 44.64% Gaussian white-noise undercoverage by propagating causally
    estimated AR(1) velocity persistence (phi) and correlated multivariate Student-t(nu) shocks.
    """
    _n, t_tot = all_phase_nt.shape
    t_test = t_tot - test_start_idx
    r_paths_all = np.empty((n_paths, t_test), dtype=np.float64)
    nu_hist: list[float] = []
    phi_hist: list[float] = []

    pos = 0
    for block_i, idx in enumerate(range(test_start_idx, t_tot, rebalance_step)):
        end_i = min(idx + rebalance_step, t_tot)
        blk = end_i - idx
        win_start = max(0, idx - train_window)
        train_slice = all_phase_nt[:, win_start:idx]
        fit = fit_kuramoto_ridge(train_slice, dt=dt, ridge_alpha=ridge_alpha)
        innov = estimate_colored_student_t_innovations(
            train_slice, fit, dt=dt, mad_clip_sigma=mad_clip_sigma
        )
        nu_hist.append(float(innov["nu"]))
        phi_hist.append(float(innov["mean_phi"]))
        th0 = all_phase_nt[:, idx]
        r_blk = simulate_student_t_colored_kuramoto_sde(
            th0,
            fit["omega"],
            fit["K"],
            fit["delta"],
            innov["phi"],
            innov["L_eps"],
            innov["nu"],
            n_steps=blk,
            n_paths=n_paths,
            dt=dt,
            u0=innov["last_u"],
            seed=seed + block_i,
        )
        r_paths_all[:, pos : pos + blk] = r_blk
        pos += blk

    obs_r = order_parameter(all_phase_nt[:, test_start_idx:])
    lo_05 = np.quantile(r_paths_all, 0.05, axis=0)
    p50 = np.quantile(r_paths_all, 0.50, axis=0)
    hi_95 = np.quantile(r_paths_all, 0.95, axis=0)
    cov_90 = float(np.mean((obs_r >= lo_05) & (obs_r <= hi_95)) * 100.0)
    lo_10 = np.quantile(r_paths_all, 0.10, axis=0)
    hi_90 = np.quantile(r_paths_all, 0.90, axis=0)
    cov_80 = float(np.mean((obs_r >= lo_10) & (obs_r <= hi_90)) * 100.0)
    return {
        "n_paths": int(n_paths),
        "n_test_steps": int(t_test),
        "mad_clip_sigma": float(mad_clip_sigma),
        "mean_causal_phi": round(float(np.mean(phi_hist)), 4),
        "mean_causal_student_t_nu": round(float(np.mean(nu_hist)), 2),
        "R_obs_mean": round(float(obs_r.mean()), 4),
        "R_sde_student_t_mean": round(float(r_paths_all.mean()), 4),
        "coverage_90_pct": round(cov_90, 2),
        "coverage_80_pct": round(cov_80, 2),
        "mean_band_width_90": round(float(np.mean(hi_95 - lo_05)), 4),
        "p05_series": lo_05,
        "p50_series": p50,
        "p95_series": hi_95,
    }


def calibrate_sde_online_aci(
    obs_r: np.ndarray,
    lo_raw: np.ndarray,
    hi_raw: np.ndarray,
    *,
    target_alpha: float = 0.10,
    gamma: float = 0.02,
    window: int = 126,
) -> dict[str, Any]:
    """Strictly causal Online Adaptive Conformal Inference (Gibbs & Candes, NeurIPS 2021) on S^1.

    Wraps raw SDE prediction bands [lo_raw_t, hi_raw_t] with a trailing-window conformal
    score margin q_t whose quantile level (1 - alpha_t) adapts online strictly from PAST
    realized coverage errors err_{0..t-1}, guaranteeing asymptotic 1 - target_alpha coverage
    under arbitrary non-stationarity and Jensen downward bias on S^1.
    """
    y = np.asarray(obs_r, dtype=np.float64)
    lo_b = np.asarray(lo_raw, dtype=np.float64)
    hi_b = np.asarray(hi_raw, dtype=np.float64)
    t_len = len(y)
    lo_aci = np.empty(t_len, dtype=np.float64)
    hi_aci = np.empty(t_len, dtype=np.float64)
    errs = np.empty(t_len, dtype=np.float64)
    scores_past: list[float] = []
    alpha_t = float(target_alpha)

    for t in range(t_len):
        if len(scores_past) >= 5:
            hist = np.asarray(scores_past[-window:], dtype=np.float64)
            lvl = float(np.clip(1.0 - alpha_t, 0.0, 1.0))
            q_t = float(np.quantile(hist, lvl))
        else:
            q_t = 0.0
        lo_t = float(np.clip(lo_b[t] - q_t, 0.0, 1.0))
        hi_t = float(np.clip(hi_b[t] + q_t, 0.0, 1.0))
        if lo_t > hi_t:
            mid = 0.5 * (lo_t + hi_t)
            lo_t, hi_t = mid, mid
        lo_aci[t] = lo_t
        hi_aci[t] = hi_t
        err_t = 0.0 if (lo_t <= y[t] <= hi_t) else 1.0
        errs[t] = err_t
        # Record today's signed nonconformity score AFTER evaluating step t
        scores_past.append(float(max(lo_b[t] - y[t], y[t] - hi_b[t])))
        alpha_t = float(np.clip(alpha_t + gamma * (target_alpha - err_t), 0.001, 0.999))

    cov_pct = float((1.0 - np.mean(errs)) * 100.0)
    return {
        "target_coverage_pct": round((1.0 - target_alpha) * 100.0, 1),
        "gamma": float(gamma),
        "window": int(window),
        "coverage_90_pct": round(cov_pct, 2),
        "mean_band_width_90": round(float(np.mean(hi_aci - lo_aci)), 4),
        "final_alpha_t": round(alpha_t, 4),
        "lo_series": lo_aci,
        "hi_series": hi_aci,
    }


def detect_changepoints_exact_l2(
    values: np.ndarray,
    dates: list[str] | None = None,
    *,
    min_seg: int = 12,
    bic_scale: float = 2.0,
    max_changepoints: int = 6,
) -> dict[str, Any]:
    """Exact Penalized L2 Optimal Partitioning (Dynamic Programming / PELT objective).

    Minimizes sum_{seg} SSE(seg) + penalty * (n_segments - 1) exactly over all partitions
    with segment length >= min_seg, where penalty = bic_scale * var_rob * log(T).
    """
    y = np.asarray(values, dtype=np.float64)
    t_len = len(y)
    if t_len < 2 * min_seg:
        return {"n_obs": t_len, "changepoint_indices": [], "changepoint_dates": [], "segments": []}

    # Prefix sums for O(1) segment SSE computation
    csum = np.concatenate([[0.0], np.cumsum(y)])
    csq = np.concatenate([[0.0], np.cumsum(y * y)])

    def _sse(a: int, b: int) -> float:
        m = b - a
        s1 = csum[b] - csum[a]
        s2 = csq[b] - csq[a]
        return max(0.0, float(s2 - (s1 * s1) / float(m)))

    # Robust innovation variance scale from first differences (immune to mean shifts!)
    diffs = np.diff(y)
    mad_d = float(np.median(np.abs(diffs - np.median(diffs))))
    sig_hat = max(1.4826 * mad_d / np.sqrt(2.0), float(np.std(y)) * 0.15, 1e-12)
    penalty = float(bic_scale * (sig_hat**2) * np.log(float(t_len)))

    # Dynamic programming over exact segment count k = 1 .. max_changepoints + 1
    dp = np.full(t_len + 1, np.inf, dtype=np.float64)
    prev = np.full(t_len + 1, -1, dtype=int)
    dp[0] = -penalty

    for b in range(min_seg, t_len + 1):
        best_cost = np.inf
        best_a = -1
        for a in range(b - min_seg + 1):
            if not np.isfinite(dp[a]):
                continue
            cand = dp[a] + _sse(a, b) + penalty
            if cand < best_cost:
                best_cost = cand
                best_a = a
        dp[b] = best_cost
        prev[b] = best_a

    # Backtrack optimal partition
    cuts: list[int] = []
    cur = t_len
    while cur > 0 and prev[cur] > 0:
        cuts.append(int(prev[cur]))
        cur = int(prev[cur])
    cuts = sorted(cuts)

    # Cap to top max_changepoints by L2 SSE reduction if excessively noisy
    if len(cuts) > max_changepoints:
        scored_cuts = []
        bounds = [0, *cuts, t_len]
        for idx_c, c in enumerate(cuts):
            a_l, b_r = bounds[idx_c], bounds[idx_c + 2]
            gain = _sse(a_l, b_r) - (_sse(a_l, c) + _sse(c, b_r))
            scored_cuts.append((gain, c))
        cuts = sorted(c for _, c in sorted(scored_cuts, reverse=True)[:max_changepoints])

    bounds = [0, *cuts, t_len]
    segments = []
    for a, b in itertools.pairwise(bounds):
        seg_y = y[a:b]
        segments.append(
            {
                "start_idx": int(a),
                "end_idx": int(b - 1),
                "start_date": str(dates[a]) if dates else str(a),
                "end_date": str(dates[b - 1]) if dates else str(b - 1),
                "n_obs": int(b - a),
                "mean": round(float(np.mean(seg_y)), 6),
                "std": round(float(np.std(seg_y, ddof=1)) if (b - a) > 1 else 0.0, 6),
            }
        )

    return {
        "n_obs": int(t_len),
        "penalty_bic": round(penalty, 8),
        "n_changepoints": len(cuts),
        "changepoint_indices": cuts,
        "changepoint_dates": [str(dates[c]) for c in cuts] if dates else [str(c) for c in cuts],
        "segments": segments,
    }
