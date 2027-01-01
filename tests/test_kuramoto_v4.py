"""Unit tests for Kuramoto v4 Colored Student-t SDE and Exact Penalized L2 Changepoint Detection."""

from __future__ import annotations

import numpy as np

from kuramoto_v2.core import (
    calibrate_sde_online_aci,
    detect_changepoints_exact_l2,
    run_adaptive_student_t_kuramoto_sde_oos,
    wrap_to_pi,
)


def test_exact_l2_changepoint_recovers_planted_structural_breaks() -> None:
    rng = np.random.default_rng(17)
    seg1 = rng.normal(0.0, 0.12, size=50)
    seg2 = rng.normal(1.8, 0.12, size=50)
    seg3 = rng.normal(-1.2, 0.12, size=50)
    y = np.concatenate([seg1, seg2, seg3])
    dates = [f"2020-{(i // 30) + 1:02d}-{(i % 28) + 1:02d}" for i in range(len(y))]

    res = detect_changepoints_exact_l2(y, dates=dates, min_seg=15, bic_scale=2.5)
    assert res["n_changepoints"] == 2
    assert abs(res["changepoint_indices"][0] - 50) <= 2
    assert abs(res["changepoint_indices"][1] - 100) <= 2
    assert len(res["segments"]) == 3
    assert abs(res["segments"][1]["mean"] - 1.8) < 0.15


def test_exact_l2_changepoint_no_false_breaks_on_stationary_noise() -> None:
    rng = np.random.default_rng(42)
    y = rng.normal(0.5, 0.25, size=140)
    res = detect_changepoints_exact_l2(y, min_seg=15, bic_scale=2.5)
    assert res["n_changepoints"] == 0


def test_adaptive_colored_student_t_sde_zero_lookahead_and_calibration() -> None:
    rng = np.random.default_rng(31)
    n, t_tot = 4, 220
    # Generate strongly autocorrelated heavy-tailed phase trajectory on S^1
    ph = np.zeros((n, t_tot), dtype=np.float64)
    u = np.zeros(n, dtype=np.float64)
    for t in range(1, t_tot):
        u = 0.65 * u + rng.standard_t(df=4.0, size=n) * 0.03
        ph[:, t] = wrap_to_pi(ph[:, t - 1] + 0.04 + u)

    res1 = run_adaptive_student_t_kuramoto_sde_oos(
        ph, test_start_idx=120, train_window=80, rebalance_step=20, n_paths=60, seed=5
    )
    ph2 = ph.copy()
    ph2[:, 140:] = rng.uniform(-np.pi, np.pi, size=(n, t_tot - 140))
    res2 = run_adaptive_student_t_kuramoto_sde_oos(
        ph2, test_start_idx=120, train_window=80, rebalance_step=20, n_paths=60, seed=5
    )
    # Zero lookahead on block 0 (indices 120..139)
    assert np.allclose(res1["p50_series"][:20], res2["p50_series"][:20], atol=1e-12)
    assert res1["mean_causal_phi"] > 0.25
    assert 3.0 <= res1["mean_causal_student_t_nu"] <= 20.0
    assert 40.0 <= res1["coverage_90_pct"] <= 100.0


def test_online_aci_achieves_nominal_coverage_with_zero_lookahead() -> None:
    rng = np.random.default_rng(77)
    t_len = 600
    # Synthetic biased & regime-shifting R_obs series where raw band undercovers badly
    obs = np.clip(0.85 + 0.06 * np.sin(np.linspace(0, 12, t_len)) + rng.normal(0, 0.04, t_len), 0.1, 0.99)
    pred = np.clip(0.82 + 0.06 * np.sin(np.linspace(0, 12, t_len)) + rng.normal(0, 0.02, t_len), 0.1, 0.99)
    lo_raw = np.clip(pred - 0.03, 0.0, 1.0)
    hi_raw = np.clip(pred + 0.02, 0.0, 1.0)  # biased & overconfident raw band!

    aci1 = calibrate_sde_online_aci(obs, lo_raw, hi_raw, target_alpha=0.10, gamma=0.02, window=100)
    obs2 = obs.copy()
    obs2[300:] = 0.20
    aci2 = calibrate_sde_online_aci(obs2, lo_raw, hi_raw, target_alpha=0.10, gamma=0.02, window=100)
    # Exact zero lookahead through step 300 (interval at t=300 depends only on 0..299!)
    assert np.allclose(aci1["lo_series"][:301], aci2["lo_series"][:301], atol=1e-12)
    assert np.allclose(aci1["hi_series"][:301], aci2["hi_series"][:301], atol=1e-12)
    assert 85.0 <= aci1["coverage_90_pct"] <= 95.0


def test_interactive_lab_html_populates_structural_changepoints(tmp_path) -> None:
    """Prevent empty Table 2 key-mismatch regressions in output/interactive_kuramoto_lab.html."""
    from pathlib import Path

    from build_interactive_ui import build_interactive_kuramoto_lab

    repo_root = Path(__file__).resolve().parents[1]
    out_html = build_interactive_kuramoto_lab(
        summary_path=repo_root / "output" / "results_summary.json",
        out_html=tmp_path / "lab.html",
    )
    txt = out_html.read_text(encoding="utf-8")
    assert "<tbody><tr>" in txt
    assert "2013-02-15" in txt
    assert "2023-12-14" in txt
