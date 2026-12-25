"""Core mathematically verified modified Kuramoto ODE, causal phase extraction,
exact trigonometric Ridge system identification, circular statistics, and surrogate nulls.

Equation (attractive coupling for c_ij = K_ij cos(delta_ij) > 0):
    d(theta_i)/dt = omega_i - sum_{j != i} K_ij * sin(theta_i - theta_j - delta_ij)
                  = omega_i + sum_{j != i} [c_ij * sin(theta_j - theta_i) + s_ij * cos(theta_j - theta_i)]
where K_ij = sqrt(c_ij^2 + s_ij^2) and delta_ij = atan2(s_ij, c_ij).
"""

from __future__ import annotations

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
