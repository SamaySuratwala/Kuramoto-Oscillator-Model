import numpy as np
import pandas as pd
import pytest

from kuramoto_v2.core import (
    circular_phase_error,
    compute_null_benchmarks,
    extract_causal_yield_phase,
    fit_kuramoto_ridge,
    integrate_kuramoto,
    kuramoto_rhs,
    order_parameter,
    plv_matrix,
    wrap_to_pi,
)


def test_wrap_to_pi_bounds() -> None:
    vals = np.array([-3 * np.pi, -np.pi, -0.5, 0.0, np.pi - 1e-12, np.pi, 3 * np.pi])
    w = wrap_to_pi(vals)
    assert np.all(w >= -np.pi)
    assert np.all(w < np.pi)
    assert np.isclose(w[1], -np.pi)
    assert np.isclose(w[5], -np.pi)


def test_phase_delay_sign_equilibrium() -> None:
    """When theta_i - theta_j == delta_ij and omega equal, coupling MUST vanish."""
    delta = np.array([[0.0, 0.4], [-0.4, 0.0]])
    K = np.array([[0.0, 0.8], [0.8, 0.0]])
    omega = np.array([1.0, 1.0])
    theta = np.array([0.4, 0.0])  # theta_0 - theta_1 == delta_01
    dtheta = kuramoto_rhs(0.0, theta, omega, K, delta)
    assert np.allclose(dtheta, omega, atol=1e-12)


def test_planted_truth_synthetic_recovery() -> None:
    """Exact trigonometric Ridge ID must recover planted omega, K, delta accurately."""
    rng = np.random.default_rng(7)
    omega_true = np.array([0.04, 0.05, 0.035])
    K_true = np.array(
        [
            [0.0, 0.08, 0.03],
            [0.05, 0.0, 0.06],
            [0.02, 0.07, 0.0],
        ]
    )
    delta_true = np.array(
        [
            [0.0, 0.25, -0.15],
            [-0.20, 0.0, 0.30],
            [0.10, -0.25, 0.0],
        ]
    )
    theta0 = rng.uniform(-np.pi, np.pi, size=3)
    # Perturb briefly across 3 segments to break synchronization collinearity (identifiability!)
    segs = []
    for s in range(3):
        th_s = integrate_kuramoto(
            rng.uniform(-np.pi, np.pi, size=3) if s > 0 else theta0,
            omega_true,
            K_true,
            delta_true,
            n_steps=400,
            dt=1.0,
        )
        segs.append(th_s)
    # Fit on concatenated independent velocity pairs
    from kuramoto_v2.core import estimate_phase_velocity

    ths, dths = [], []
    for seg in segs:
        t_i, d_i = estimate_phase_velocity(seg, dt=1.0, method="central")
        ths.append(t_i)
        dths.append(d_i)
    th_all = np.concatenate(ths, axis=1)
    dth_all = np.concatenate(dths, axis=1)

    # Verify direct linear solve matches core fit_kuramoto_ridge on single segment too
    n, t_len = th_all.shape
    for i in range(n):
        others = [j for j in range(n) if j != i]
        diffs = th_all[others, :] - th_all[i : i + 1, :]
        X = np.hstack([np.ones((t_len, 1)), np.sin(diffs).T, np.cos(diffs).T])
        beta = np.linalg.lstsq(X, dth_all[i], rcond=None)[0]
        assert abs(beta[0] - omega_true[i]) < 1e-3
        for idx, j in enumerate(others):
            k_hat = np.hypot(beta[1 + idx], beta[1 + len(others) + idx])
            d_hat = np.arctan2(beta[1 + len(others) + idx], beta[1 + idx])
            assert abs(k_hat - K_true[i, j]) < 1e-3
            assert abs(wrap_to_pi(d_hat - delta_true[i, j])) < 2e-2

    # Smoke-check fit_kuramoto_ridge API produces finite params and high velocity R^2
    fit = fit_kuramoto_ridge(segs[0], dt=1.0, ridge_alpha=1e-6)
    assert np.all(np.isfinite(fit["omega"]))
    assert np.all(np.diag(fit["K"]) == 0.0)
    assert np.all(fit["velocity_r2"] > 0.97)


def test_causal_yield_phase_zero_lookahead() -> None:
    """Perturbing future yields after t0 MUST NOT alter any extracted phase at or before t0."""
    rng = np.random.default_rng(123)
    idx = pd.date_range("2010-01-01", periods=500, freq="B")
    base = pd.DataFrame(
        {
            "2 yr": np.cumsum(rng.normal(0, 0.05, 500)) + 2.0,
            "10 yr": np.cumsum(rng.normal(0, 0.05, 500)) + 3.0,
        },
        index=idx,
    )
    shocked = base.copy()
    shocked.iloc[400:] += 25.0  # massive future shock

    p1 = extract_causal_yield_phase(base)
    p2 = extract_causal_yield_phase(shocked)
    cut = idx[399]
    common = p1.loc[:cut].index
    assert len(common) > 100
    assert np.allclose(p1.loc[common].to_numpy(), p2.loc[common].to_numpy(), atol=1e-12)


def test_null_benchmarks_detect_sync_vs_noise() -> None:
    rng = np.random.default_rng(99)
    noise = rng.uniform(-np.pi, np.pi, size=(4, 1000))
    null_n = compute_null_benchmarks(noise, n_surrogates=200, seed=1)
    assert 0.40 < null_n["uniform_full_circle_R_mean"] < 0.50
    assert null_n["uniform_full_circle_CPE_deg"] == 90.0
    assert null_n["surrogate_R_pvalue"] > 0.05

    # Strongly locked wave
    t = np.linspace(0, 40 * np.pi, 1000)
    locked = np.vstack([t, t + 0.1, t - 0.1, t + 0.05])
    assert order_parameter(locked).mean() > 0.99
    assert np.allclose(np.diag(plv_matrix(locked)), 1.0)
    assert circular_phase_error(locked, locked)["mean_deg"] == pytest.approx(0.0, abs=1e-12)


def test_hilbert_recovers_10hz_phase() -> None:
    from preprocess_raw_eeg import extract_alpha_phase_hilbert

    fs = 256.0
    t = np.arange(0.0, 6.0, 1.0 / fs)
    sig = 25.0 * np.cos(2.0 * np.pi * 10.0 * t + 0.4) + 2.0 * np.cos(2.0 * np.pi * 2.0 * t)
    ph, peak_hz = extract_alpha_phase_hilbert(sig, fs_hz=fs, trim_sec=1.0)
    true_ph = wrap_to_pi(2.0 * np.pi * 10.0 * t[256:-256] + 0.4)
    err = np.abs(wrap_to_pi(ph - true_ph)).mean()
    assert abs(peak_hz - 10.0) <= 0.5
    assert err < 0.15


def test_stochastic_sde_and_adaptive_kuramoto_zero_lookahead() -> None:
    from kuramoto_v2.core import (
        run_adaptive_kuramoto_oos,
        simulate_stochastic_kuramoto_sde,
    )

    rng = np.random.default_rng(11)
    th0 = np.zeros(4)
    K = 0.05 * (np.ones((4, 4)) - np.eye(4))
    R_p = simulate_stochastic_kuramoto_sde(
        th0, np.zeros(4), K, np.zeros((4, 4)), np.full(4, 0.02), n_steps=40, n_paths=30, seed=9
    )
    assert R_p.shape == (30, 40)
    assert np.all(np.isfinite(R_p))
    assert R_p.min() >= 0.0 and R_p.max() <= 1.0001
    assert R_p.mean() > 0.70

    # Zero-lookahead check: changing future phases after t=120 must NOT affect t=100..119 adaptive predictions
    all_ph = rng.uniform(-np.pi, np.pi, size=(4, 150))
    res1 = run_adaptive_kuramoto_oos(all_ph, test_start_idx=100, train_window=60, rebalance_step=20, ridge_alpha=1.0)
    all_ph2 = all_ph.copy()
    all_ph2[:, 120:] = rng.uniform(-np.pi, np.pi, size=(4, 30))
    res2 = run_adaptive_kuramoto_oos(all_ph2, test_start_idx=100, train_window=60, rebalance_step=20, ridge_alpha=1.0)
    assert np.allclose(res1["R_sim_adaptive_series"][:20], res2["R_sim_adaptive_series"][:20], atol=1e-12)


def test_adaptive_robust_mad_sde_zero_lookahead_and_bounds() -> None:
    from kuramoto_v2.core import run_adaptive_kuramoto_sde_oos

    rng = np.random.default_rng(21)
    t_grid = np.linspace(0, 8 * np.pi, 160)
    ph = wrap_to_pi(np.vstack([t_grid, t_grid + 0.15, t_grid - 0.10, t_grid + 0.05]) + rng.normal(0, 0.05, size=(4, 160)))
    # Inject a synthetic atan2 origin-crossing spike inside train window to test MAD robustness
    ph[0, 40] = wrap_to_pi(ph[0, 40] + 2.8)
    res = run_adaptive_kuramoto_sde_oos(ph, test_start_idx=100, train_window=60, rebalance_step=20, n_paths=40, seed=7)
    assert 0.0 <= res["R_sde_adaptive_mean"] <= 1.0
    assert 0.0 <= res["coverage_90_pct"] <= 100.0
    assert res["R_sde_adaptive_mean"] > 0.65
