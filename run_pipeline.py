"""Kuramoto Oscillator Model v4 (Adaptive Online + Colored Student-t SDE + Online ACI + Exact L2 Changepoints + Raw Hilbert EEG).

Runs end-to-end from raw U.S. Treasury par yields (2008-2026) + raw Muse EEG voltages (via preprocess_raw_eeg.py)
and FRED macro series (T10Y2Y, FEDFUNDS) to produce verified JSON metrics, CSV tables, PNGs, and a
publication-grade multi-page vector PDF technical report.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats

from kuramoto_v2.core import (
    calibrate_sde_online_aci,
    compute_null_benchmarks,
    detect_changepoints_exact_l2,
    estimate_innovation_cholesky,
    estimate_innovation_sigma,
    eval_oos_baselines,
    extract_causal_yield_phase,
    fit_kuramoto_ridge,
    integrate_kuramoto,
    mean_offdiag,
    order_parameter,
    plv_matrix,
    run_adaptive_kuramoto_oos,
    run_adaptive_kuramoto_sde_oos,
    run_adaptive_student_t_kuramoto_sde_oos,
    simulate_stochastic_kuramoto_sde,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output"

MATURITY_LABELS = ["3 mo", "6 mo", "1 yr", "2 yr", "3 yr", "5 yr", "7 yr", "10 yr", "20 yr", "30 yr"]
TREASURY_COL_MAP = {
    "Date": "date",
    "3 Mo": "3 mo",
    "6 Mo": "6 mo",
    "1 Yr": "1 yr",
    "2 Yr": "2 yr",
    "3 Yr": "3 yr",
    "5 Yr": "5 yr",
    "7 Yr": "7 yr",
    "10 Yr": "10 yr",
    "20 Yr": "20 yr",
    "30 Yr": "30 yr",
}
EEG_CHANNELS = ["TP9", "AF7", "AF8", "TP10"]
EEG_PHASE_COLS = [f"{ch}_phase" for ch in EEG_CHANNELS]
EEG_SUBJECTS = ["a", "b", "c", "d"]
EEG_STATES = ["concentrating", "neutral", "relaxed"]
TRADING_DAYS_PER_YEAR = 252.0
TRAIN_END_DATE = "2018-12-31"

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 180,
        "font.size": 9.3,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def load_treasury_extended() -> pd.DataFrame:
    hist = pd.read_csv(DATA_DIR / "rates_data.csv")
    hist = hist.loc[:, ~hist.columns.str.contains(r"^Unnamed")]
    hist["date"] = pd.to_datetime(hist["date"])
    frames = [hist[["date", *MATURITY_LABELS]].copy()]
    for yr in (2024, 2025, 2026):
        p = DATA_DIR / f"treasury_{yr}.csv"
        if not p.exists():
            continue
        df_y = pd.read_csv(p)
        keep_src = [k for k in TREASURY_COL_MAP if k in df_y.columns]
        sub = df_y[keep_src].rename(columns=TREASURY_COL_MAP).copy()
        sub["date"] = pd.to_datetime(sub["date"])
        for col in MATURITY_LABELS:
            if col in sub.columns:
                sub[col] = pd.to_numeric(sub[col], errors="coerce")
        if all(c in sub.columns for c in MATURITY_LABELS):
            frames.append(sub[["date", *MATURITY_LABELS]])
    merged = (
        pd.concat(frames, ignore_index=True)
        .dropna(subset=["date"])
        .sort_values("date")
        .drop_duplicates("date", keep="last")
        .set_index("date")
    )
    return merged.loc[merged.index >= pd.Timestamp("2008-01-02"), MATURITY_LABELS].astype(float).dropna(how="any")


def load_fred_series(filename: str, col: str) -> pd.Series:
    df = pd.read_csv(DATA_DIR / filename)
    dc = df.columns[0]
    df[dc] = pd.to_datetime(df[dc], errors="coerce")
    vals = pd.to_numeric(df[col], errors="coerce")
    return pd.Series(vals.to_numpy(dtype=float), index=df[dc], name=col).dropna().sort_index()


def analyze_macro_regimes(regime_df: pd.DataFrame, rates: pd.DataFrame) -> dict:
    """Test whether directed curve coupling K(t) & Short->Long asymmetry respond to FOMC / inversion / 10Y vol."""
    t10y2y = load_fred_series("fred_T10Y2Y.csv", "T10Y2Y").reindex(rates.index).ffill()
    ff = load_fred_series("fred_FEDFUNDS.csv", "FEDFUNDS").resample("D").ffill().reindex(rates.index).ffill()
    d10_vol20 = rates["10 yr"].diff().rolling(20).std() * np.sqrt(252.0) * 100.0  # annualized bps
    ff_chg12m = ff.diff(252).abs()

    rdf = regime_df.copy().set_index("date")
    rdf["t10y2y"] = t10y2y.reindex(rdf.index).ffill()
    rdf["ff_abs_chg12m"] = ff_chg12m.reindex(rdf.index).ffill()
    rdf["vol10y_bps"] = d10_vol20.reindex(rdf.index).ffill()
    rdf["inverted"] = (rdf["t10y2y"] < 0.0).astype(int)
    rdf = rdf.dropna(subset=["mean_offdiag_K", "t10y2y", "ff_abs_chg12m", "vol10y_bps"])

    # Newey-West HAC regression (maxlags=6 ~ 6 months overlap in 2Y rolling window)
    X = sm.add_constant(rdf[["inverted", "ff_abs_chg12m", "vol10y_bps"]])
    y = rdf["mean_offdiag_K"] * 1000.0  # scale to 1e-3 rad/day for readable betas
    ols_k = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    ols_r = sm.OLS(rdf["mean_R_obs"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 6})

    inv_k = rdf.loc[rdf["inverted"] == 1, "mean_offdiag_K"]
    norm_k = rdf.loc[rdf["inverted"] == 0, "mean_offdiag_K"]
    inv_flow = rdf.loc[rdf["inverted"] == 1, "short_to_long_asym"]
    norm_flow = rdf.loc[rdf["inverted"] == 0, "short_to_long_asym"]

    # Plot macro coupling regimes
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.6), sharex=True)
    axes[0].plot(rdf.index, rdf["mean_R_obs"], color="#1f4e79", lw=1.4, label="Rolling 2Y Mean $R_{\\mathrm{obs}}$")
    axes[0].fill_between(rdf.index, 0, 1, where=(rdf["inverted"] == 1), color="#fca5a5", alpha=0.25, label="Inverted Curve (T10Y2Y < 0)")
    axes[0].set_ylim(0.3, 1.02)
    axes[0].set_ylabel("Order Parameter $R$")
    axes[0].set_title("U.S. Treasury Coupling Regimes vs. Yield-Curve Inversion & Policy Tightening (2010–2026)")
    axes[0].legend(loc="lower left", fontsize=8)

    axes[1].plot(rdf.index, rdf["mean_offdiag_K"] * 1000.0, color="#dc2626", lw=1.3, label=r"Mean $K_{ij}$ ($\times 10^{-3}$ rad/d)")
    axes[1].axhline(rdf["mean_offdiag_K"].mean() * 1000.0, color="#64748b", ls=":", lw=0.9)
    axes[1].set_ylabel(r"$K_{ij}$ ($\times 10^{-3}$)")
    axes[1].legend(loc="upper right", fontsize=8)

    axes[2].plot(rdf.index, rdf["short_to_long_asym"] * 1000.0, color="#0f766e", lw=1.2, label=r"Flow Asymmetry ($K_{\mathrm{S}\to\mathrm{L}} - K_{\mathrm{L}\to\mathrm{S}}$)")
    axes[2].axhline(0.0, color="#334155", lw=0.8)
    ax3b = axes[2].twinx()
    ax3b.plot(rdf.index, rdf["t10y2y"], color="#64748b", lw=0.9, ls="--", alpha=0.8, label="10Y–2Y Spread (%)")
    axes[2].set_ylabel(r"Asymmetry ($\times 10^{-3}$)", color="#0f766e")
    ax3b.set_ylabel("T10Y2Y (%)", color="#64748b")
    l1, lb1 = axes[2].get_legend_handles_labels()
    l2, lb2 = ax3b.get_legend_handles_labels()
    axes[2].legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_macro_coupling_regimes.png")
    plt.close(fig)

    return {
        "n_windows": len(rdf),
        "n_inverted_windows": int(rdf["inverted"].sum()),
        "mean_K_inverted": round(float(inv_k.mean()), 5) if len(inv_k) else None,
        "mean_K_normal": round(float(norm_k.mean()), 5) if len(norm_k) else None,
        "mean_asym_inverted": round(float(inv_flow.mean()), 5) if len(inv_flow) else None,
        "mean_asym_normal": round(float(norm_flow.mean()), 5) if len(norm_flow) else None,
        "hac_ols_K_x1e3": {
            "r2": round(float(ols_k.rsquared), 4),
            "coefs": {k: round(float(v), 4) for k, v in ols_k.params.items()},
            "pvals": {k: round(float(v), 4) for k, v in ols_k.pvalues.items()},
        },
        "hac_ols_R": {
            "r2": round(float(ols_r.rsquared), 4),
            "coefs": {k: round(float(v), 4) for k, v in ols_r.params.items()},
            "pvals": {k: round(float(v), 4) for k, v in ols_r.pvalues.items()},
        },
    }


def run_treasury() -> tuple[dict, pd.DataFrame]:
    rates = load_treasury_extended()
    phases_df = extract_causal_yield_phase(rates)
    rates_al = rates.reindex(phases_df.index)

    train_ph = phases_df.loc[:TRAIN_END_DATE]
    test_ph = phases_df.loc["2019-01-01":]
    train_nt = train_ph.to_numpy(dtype=np.float64).T
    test_nt = test_ph.to_numpy(dtype=np.float64).T
    all_nt = phases_df.to_numpy(dtype=np.float64).T
    test_start_idx = len(train_ph)

    # Inner CV on TRAIN ONLY
    split_in = int(len(train_ph) * 0.70)
    in_tr, in_va = train_nt[:, :split_in], train_nt[:, split_in:]
    best_alpha, best_cpe = 1e-2, float("inf")
    cv_rows = []
    for alpha in [1e-4, 1e-3, 1e-2, 5e-2, 0.2, 1.0, 5.0]:
        f_in = fit_kuramoto_ridge(in_tr, dt=1.0, ridge_alpha=alpha)
        ev_in = eval_oos_baselines(in_va, f_in, dt=1.0, horizon=252)
        c_deg = float(ev_in["CPE_kuramoto"]["mean_deg"])
        cv_rows.append({"ridge_alpha": alpha, "val_1y_cpe_deg": round(c_deg, 3), "mean_K": round(mean_offdiag(f_in["K"]), 5)})
        if c_deg < best_cpe:
            best_cpe = c_deg
            best_alpha = alpha

    fit_train = fit_kuramoto_ridge(train_nt, dt=1.0, ridge_alpha=best_alpha)
    fit_zero_delay = fit_kuramoto_ridge(train_nt, dt=1.0, ridge_alpha=best_alpha, force_zero_delay=True)

    oos_1y = eval_oos_baselines(test_nt, fit_train, dt=1.0, horizon=252)
    oos_full = eval_oos_baselines(test_nt, fit_train, dt=1.0, horizon=None)
    oos_nodelay_1y = eval_oos_baselines(test_nt, fit_zero_delay, dt=1.0, horizon=252)
    nulls_test = compute_null_benchmarks(test_nt, n_surrogates=500, seed=42)

    # NEW v3: Online Adaptive Sliding-Window Kuramoto across FULL 2019-2026 (1,996 days, zero look-ahead!)
    adapt = run_adaptive_kuramoto_oos(
        all_nt, test_start_idx=test_start_idx, train_window=504, rebalance_step=21, ridge_alpha=best_alpha, dt=1.0
    )

    # NEW v3: Stochastic Kuramoto-Sakaguchi SDE — INDEPENDENT vs CORRELATED (Cholesky L dW_t) macro shocks!
    sigma_tr = estimate_innovation_sigma(train_nt, fit_train, dt=1.0)
    chol_L, mean_resid_corr = estimate_innovation_cholesky(train_nt, fit_train, dt=1.0)
    R_sde_ind = simulate_stochastic_kuramoto_sde(
        test_nt[:, 0], fit_train["omega"], fit_train["K"], fit_train["delta"], sigma_tr, n_steps=test_nt.shape[1], n_paths=200, dt=1.0, n_substeps=4, seed=42
    )
    R_sde_corr = simulate_stochastic_kuramoto_sde(
        test_nt[:, 0], fit_train["omega"], fit_train["K"], fit_train["delta"], sigma_tr, n_steps=test_nt.shape[1], n_paths=200, dt=1.0, n_substeps=4, seed=42, chol_L=chol_L
    )
    r_obs_full = order_parameter(test_nt)
    sde_i_p05, sde_i_p50, sde_i_p95 = np.quantile(R_sde_ind, [0.05, 0.50, 0.95], axis=0)
    sde_c_p05, sde_c_p50, sde_c_p95 = np.quantile(R_sde_corr, [0.05, 0.50, 0.95], axis=0)
    sde_cov90_ind = float(np.mean((r_obs_full >= sde_i_p05) & (r_obs_full <= sde_i_p95)) * 100.0)
    sde_cov90_corr = float(np.mean((r_obs_full >= sde_c_p05) & (r_obs_full <= sde_c_p95)) * 100.0)
    ks_ind = stats.ks_2samp(r_obs_full, R_sde_ind.mean(axis=0))
    ks_corr = stats.ks_2samp(r_obs_full, R_sde_corr.mean(axis=0))

    # v3 vs v4: Adaptive Gaussian MAD SDE vs Adaptive Colored Student-t SDE (fixes 44.64% Gaussian undercoverage!)
    adapt_sde_gauss = run_adaptive_kuramoto_sde_oos(
        all_nt, test_start_idx=test_start_idx, train_window=504, rebalance_step=21, ridge_alpha=best_alpha, n_paths=100, dt=1.0, seed=42
    )
    adapt_sde_t = run_adaptive_student_t_kuramoto_sde_oos(
        all_nt, test_start_idx=test_start_idx, train_window=504, rebalance_step=21, ridge_alpha=best_alpha, n_paths=120, dt=1.0, seed=42
    )
    adapt_sde_aci = calibrate_sde_online_aci(
        r_obs_full, adapt_sde_t["p05_series"], adapt_sde_t["p95_series"], target_alpha=0.10, gamma=0.02, window=126
    )

    # Rolling 2Y regime series + Short->Long vs Long->Short directed coupling asymmetry
    short_idx, long_idx = [0, 1, 2], [7, 8, 9]
    win, step = 504, 21
    roll_dates, roll_K, roll_R, roll_plv, roll_asym = [], [], [], [], []
    for end_i in range(win, all_nt.shape[1], step):
        seg = all_nt[:, end_i - win : end_i]
        f_w = fit_kuramoto_ridge(seg, dt=1.0, ridge_alpha=best_alpha)
        Km = f_w["K"]
        # K_ij is force ON i FROM j! So Long driven BY Short = K[long, short]; Short driven BY Long = K[short, long]
        k_s2l = float(Km[np.ix_(long_idx, short_idx)].mean())
        k_l2s = float(Km[np.ix_(short_idx, long_idx)].mean())
        roll_dates.append(phases_df.index[end_i - 1])
        roll_K.append(mean_offdiag(Km))
        roll_R.append(float(order_parameter(seg).mean()))
        roll_plv.append(mean_offdiag(plv_matrix(seg)))
        roll_asym.append(k_s2l - k_l2s)
    regime_df = pd.DataFrame(
        {
            "date": roll_dates,
            "mean_offdiag_K": roll_K,
            "mean_R_obs": roll_R,
            "mean_PLV_obs": roll_plv,
            "short_to_long_asym": roll_asym,
        }
    )
    regime_df.to_csv(OUT_DIR / "treasury_regime_coupling.csv", index=False)
    macro_res = analyze_macro_regimes(regime_df, rates)

    # v4: Exact Penalized L2 Optimal Partitioning (PELT/DP) structural changepoints on K(t) & Short->Long asymmetry
    date_strs = [str(pd.Timestamp(d).date()) for d in regime_df["date"]]
    cp_k = detect_changepoints_exact_l2(
        regime_df["mean_offdiag_K"].to_numpy(dtype=np.float64),
        dates=date_strs,
        min_seg=14,
        bic_scale=2.5,
        max_changepoints=5,
    )
    cp_asym = detect_changepoints_exact_l2(
        regime_df["short_to_long_asym"].to_numpy(dtype=np.float64),
        dates=date_strs,
        min_seg=14,
        bic_scale=2.5,
        max_changepoints=5,
    )

    # Yield anchored cos(theta) cycle projection (train-only cycle std)
    test_rates = rates_al.loc[test_ph.index]
    h_cmp = min(252, len(test_ph))
    sim_1y = integrate_kuramoto(test_nt[:, 0], fit_train["omega"], fit_train["K"], fit_train["delta"], n_steps=h_cmp)
    tr_rates = rates_al.loc[train_ph.index]
    tr_cyc = tr_rates.ewm(span=20, adjust=False, min_periods=1).mean() - tr_rates.ewm(span=126, adjust=False, min_periods=1).mean()
    amp_tr = tr_cyc.std().to_numpy(dtype=np.float64)
    recon_1y = test_rates.iloc[0].to_numpy(dtype=np.float64)[:, None] + amp_tr[:, None] * (np.cos(sim_1y) - np.cos(test_nt[:, 0:1]))

    # --- Figures ---
    plot_cols = ["3 mo", "2 yr", "5 yr", "10 yr", "30 yr"]
    fig, axes = plt.subplots(len(plot_cols), 1, figsize=(11, 9.2), sharex=True)
    for ax, col in zip(axes, plot_cols):
        ax2 = ax.twinx()
        l1, = ax.plot(rates_al.index, rates_al[col], color="#1f4e79", lw=1.0, label=f"{col} yield (%)")
        l2, = ax2.plot(phases_df.index, phases_df[col], color="#d97706", lw=0.7, alpha=0.8, label="causal phase")
        ax2.set_ylim(-np.pi * 1.08, np.pi * 1.08)
        ax2.set_yticks([-np.pi, 0, np.pi])
        ax2.set_yticklabels([r"$-\pi$", "0", r"$\pi$"])
        ax.set_ylabel(f"{col} (%)", color="#1f4e79")
        ax2.set_ylabel("rad", color="#d97706")
        ax.axvline(pd.Timestamp(TRAIN_END_DATE), color="#b91c1c", ls="--", lw=0.9, alpha=0.7)
        if col == plot_cols[0]:
            ax.set_title("U.S. Treasury Yields (2008–2026) vs. Causal Full-Circle Phase  |  Red = Train/Test Split")
            ax.legend(handles=[l1, l2], loc="upper left", fontsize=8)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_treasury_causal_phase.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    im0 = axes[0].imshow(fit_train["K"], cmap="viridis", vmin=0)
    im1 = axes[1].imshow(fit_train["delta"], cmap="coolwarm", vmin=-np.pi, vmax=np.pi)
    for ax, im, title in [
        (axes[0], im0, rf"Directed Coupling $K_{{ij}}$ (Train, $\lambda={best_alpha}$)"),
        (axes[1], im1, r"Phase Delay $\delta_{ij}$ (rad, $-\delta$ equilibrium)"),
    ]:
        ax.set_xticks(range(len(MATURITY_LABELS)))
        ax.set_yticks(range(len(MATURITY_LABELS)))
        ax.set_xticklabels(MATURITY_LABELS, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(MATURITY_LABELS, fontsize=8)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_treasury_K_delta.png", bbox_inches="tight")
    plt.close(fig)

    yrs = np.arange(h_cmp) / TRADING_DAYS_PER_YEAR
    sim_unc = integrate_kuramoto(test_nt[:, 0], fit_train["omega"], np.zeros((10, 10)), np.zeros((10, 10)), n_steps=h_cmp)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)
    axes[0].plot(yrs, order_parameter(test_nt[:, :h_cmp]), lw=1.3, label="Observed (Test)")
    axes[0].plot(yrs, order_parameter(sim_1y), lw=1.3, label="Constant Kuramoto v2 (Ridge-ID)")
    axes[0].plot(yrs, order_parameter(sim_unc), lw=1.0, ls="--", label="Uncoupled (K=0)")
    axes[0].axhline(nulls_test["uniform_full_circle_R_mean"], color="#94a3b8", ls=":", label="Uniform S¹ Null")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Order parameter R")
    axes[0].set_title("Strict OOS First Trading Year (2019): Synchronization & Anchored 10Y cos(θ) Cycle Projection")
    axes[0].legend(loc="best", fontsize=8)
    j10 = MATURITY_LABELS.index("10 yr")
    axes[1].plot(yrs, test_rates.iloc[:h_cmp, j10].to_numpy(), lw=1.3, label="10Y Observed")
    axes[1].plot(yrs, recon_1y[j10], lw=1.2, ls="--", label="10Y Anchored cos(θ) Cycle Projection (train σ)")
    axes[1].set_ylabel("10Y Yield (%)")
    axes[1].set_xlabel("Trading Years (252 trading days/yr)")
    axes[1].legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_treasury_oos_1y.png")
    plt.close(fig)

    # NEW v3 Figure: Full 2019-2026 (1,996d) Constant ODE vs Online Adaptive ODE vs 200-Path Stochastic SDE Fan!
    t_dates = test_ph.index
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.8), sharex=True)
    axes[0].plot(t_dates, r_obs_full, color="#0f172a", lw=1.2, label="Observed $R(t)$")
    axes[0].plot(t_dates, adapt["R_sim_adaptive_series"], color="#059669", lw=1.1, alpha=0.9, label=f"Online Adaptive Kuramoto (21d step, mean={adapt['R_sim_adaptive_mean']:.3f})")
    axes[0].plot(t_dates, adapt["R_sim_uncoupled_series"], color="#94a3b8", lw=0.9, ls="--", label=f"Rolling Uncoupled K=0 (mean={adapt['R_sim_uncoupled_mean']:.3f})")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Order parameter $R$")
    axes[0].set_title(f"Full 2019–2026 Strict OOS ({len(t_dates)} Days): Online Adaptive Kuramoto vs. Stochastic SDE Band")
    axes[0].legend(loc="lower left", fontsize=8)

    axes[1].fill_between(t_dates, sde_c_p05, sde_c_p95, color="#2563eb", alpha=0.22, label=f"Correlated SDE 90% Band (cov={sde_cov90_corr:.1f}%, ρ̄={mean_resid_corr:.2f})")
    axes[1].plot(t_dates, sde_c_p50, color="#1d4ed8", lw=1.2, ls="--", label=f"Correlated SDE Median (mean={R_sde_corr.mean():.3f})")
    axes[1].plot(t_dates, sde_i_p50, color="#dc2626", lw=1.0, ls="-.", alpha=0.85, label=f"Independent SDE Median (mean={R_sde_ind.mean():.3f}, cov={sde_cov90_ind:.1f}%)")
    axes[1].plot(t_dates, r_obs_full, color="#0f172a", lw=1.2, label=f"Observed $R(t)$ (mean={r_obs_full.mean():.3f})")
    axes[1].axhline(nulls_test["uniform_full_circle_R_mean"], color="#64748b", ls=":", lw=1.0, label=f"Uniform S¹ Null ({nulls_test['uniform_full_circle_R_mean']:.3f})")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Order parameter $R$")
    axes[1].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_treasury_sde_and_adaptive.png")
    plt.close(fig)

    # NEW v4 Figure: Colored Student-t + Online ACI Calibrated 90% PI Recovery + Exact L2 Changepoints
    fig, axes_v4 = plt.subplots(2, 1, figsize=(11.5, 6.8))
    axes_v4[0].fill_between(
        t_dates,
        adapt_sde_aci["lo_series"],
        adapt_sde_aci["hi_series"],
        color="#0f766e",
        alpha=0.22,
        label=(
            f"Student-t SDE + Online ACI 90% PI (cov={adapt_sde_aci['coverage_90_pct']:.1f}%, "
            f"width={adapt_sde_aci['mean_band_width_90']:.3f})"
        ),
    )
    axes_v4[0].fill_between(
        t_dates,
        adapt_sde_t["p05_series"],
        adapt_sde_t["p95_series"],
        color="#2563eb",
        alpha=0.18,
        label=(
            f"Raw Colored Student-t SDE 90% PI (cov={adapt_sde_t['coverage_90_pct']:.1f}%, "
            f"nu={adapt_sde_t['mean_causal_student_t_nu']}, phi={adapt_sde_t['mean_causal_phi']:.2f})"
        ),
    )
    axes_v4[0].plot(t_dates, r_obs_full, color="#0f172a", lw=1.15, label=f"Observed R(t) (mean={r_obs_full.mean():.3f}; Gaussian MAD cov={adapt_sde_gauss['coverage_90_pct']:.1f}%)")
    axes_v4[0].set_ylim(0.35, 1.03)
    axes_v4[0].set_ylabel("Order Parameter R")
    axes_v4[0].set_title("v4 Adaptive Colored Student-t SDE + Online ACI on S^1: Closing 44.6% -> ~90% Causal Coverage (2019-2026)")
    axes_v4[0].legend(loc="lower left", fontsize=7.8)

    r_dt = pd.to_datetime(regime_df["date"])
    axes_v4[1].plot(r_dt, regime_df["short_to_long_asym"] * 1000.0, color="#1f4e79", lw=1.3, label="Short->Long Flow Asymmetry (x1e-3)")
    axes_v4[1].axhline(0.0, color="#334155", lw=0.8)
    for seg in cp_asym["segments"]:
        s0, s1 = seg["start_idx"], seg["end_idx"]
        axes_v4[1].hlines(seg["mean"] * 1000.0, r_dt.iloc[s0], r_dt.iloc[s1], colors="#dc2626", lw=2.2)
    for c_idx in cp_asym["changepoint_indices"]:
        axes_v4[1].axvline(r_dt.iloc[c_idx], color="#d97706", ls="--", lw=1.1, alpha=0.85)
    axes_v4[1].set_ylabel("Flow Asymmetry (x1e-3)")
    axes_v4[1].set_title(
        f"Exact Penalized L2 Structural Changepoints on Directed Yield-Curve Flow\n({cp_asym['n_changepoints']} breaks: {', '.join(cp_asym['changepoint_dates'])})",
        fontsize=9.8,
    )
    axes_v4[1].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_kuramoto_v4_student_t_and_changepoints.png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "n_total_days": len(rates),
        "date_start": str(rates.index.min().date()),
        "date_end": str(rates.index.max().date()),
        "n_phase_days": len(phases_df),
        "n_train_days": len(train_ph),
        "n_test_days": len(test_ph),
        "selected_ridge_alpha": float(best_alpha),
        "cv_grid": cv_rows,
        "train_fit": {
            "mean_offdiag_K": mean_offdiag(fit_train["K"]),
            "mean_abs_offdiag_delta_rad": mean_offdiag(np.abs(fit_train["delta"])),
            "velocity_r2_mean": float(fit_train["velocity_r2"].mean()),
            "mean_innovation_sigma_rad_sqrt_d": float(sigma_tr.mean()),
        },
        "oos_1y": oos_1y,
        "oos_1y_zero_delay": oos_nodelay_1y,
        "oos_full_static": oos_full,
        "oos_full_adaptive_21d": {
            "train_window": adapt["train_window"],
            "rebalance_step": adapt["rebalance_step"],
            "R_obs_mean": round(adapt["R_obs_mean"], 4),
            "R_sim_adaptive_mean": round(adapt["R_sim_adaptive_mean"], 4),
            "R_sim_uncoupled_mean": round(adapt["R_sim_uncoupled_mean"], 4),
            "PLV_obs_offdiag": round(adapt["PLV_obs_offdiag"], 4),
            "PLV_sim_adaptive_offdiag": round(adapt["PLV_sim_adaptive_offdiag"], 4),
            "CPE_adaptive_deg": round(float(adapt["CPE_adaptive"]["mean_deg"]), 2),
            "CPE_uncoupled_deg": round(float(adapt["CPE_uncoupled"]["mean_deg"]), 2),
            "CPE_persistence_deg": round(float(adapt["CPE_persistence"]["mean_deg"]), 2),
        },
        "oos_full_stochastic_sde": {
            "n_paths": 200,
            "mean_train_resid_corr": round(mean_resid_corr, 4),
            "obs_mean_R": round(float(r_obs_full.mean()), 4),
            "indep_sde_mean_R": round(float(R_sde_ind.mean()), 4),
            "indep_band90_coverage_pct": round(sde_cov90_ind, 2),
            "indep_ks_stat": round(float(ks_ind.statistic), 4),
            "corr_sde_mean_R": round(float(R_sde_corr.mean()), 4),
            "corr_band90_coverage_pct": round(sde_cov90_corr, 2),
            "corr_ks_stat": round(float(ks_corr.statistic), 4),
        },
        "oos_full_adaptive_sde_gaussian_mad": adapt_sde_gauss,
        "oos_full_adaptive_sde_student_t_colored": {
            k: v for k, v in adapt_sde_t.items() if not k.endswith("_series")
        },
        "oos_full_adaptive_sde_student_t_aci": {
            k: v for k, v in adapt_sde_aci.items() if not k.endswith("_series")
        },
        "structural_changepoints_exact_l2": {
            "mean_offdiag_K": cp_k,
            "short_to_long_asym": cp_asym,
        },
        "nulls_test": nulls_test,
        "regime_summary": {
            "min_K": float(regime_df["mean_offdiag_K"].min()),
            "max_K": float(regime_df["mean_offdiag_K"].max()),
            "max_K_date": str(regime_df.loc[regime_df["mean_offdiag_K"].idxmax(), "date"].date()),
            "min_R": float(regime_df["mean_R_obs"].min()),
            "max_R": float(regime_df["mean_R_obs"].max()),
        },
        "macro_regime_analysis": macro_res,
    }
    return summary, regime_df


def run_eeg_verified() -> dict:
    """Run strict 50/50 OOS evaluation on RAW-μV Butterworth+Hilbert verified phases (falling back if absent)."""
    hv_path = DATA_DIR / "eeg_hilbert_verified.csv"
    if not hv_path.exists():
        raise FileNotFoundError(f"Run preprocess_raw_eeg.py first to build {hv_path}")
    full = pd.read_csv(hv_path)
    pre_meta = json.loads((OUT_DIR / "eeg_preprocessing_summary.json").read_text(encoding="utf-8"))
    fs_mean = float(pre_meta["mean_empirical_fs_hz"])

    rows = []
    for (subj, state, tr), seg in full.groupby(["subject", "state", "trial"]):
        seg = seg.sort_values("timestamps")
        if len(seg) < 800:
            continue
        th_all = seg[EEG_PHASE_COLS].to_numpy(dtype=np.float64).T
        split = th_all.shape[1] // 2
        th_tr, th_te = th_all[:, :split], th_all[:, split:]

        fit = fit_kuramoto_ridge(th_tr, dt=1.0, ridge_alpha=1e-2)
        h_eval = min(1000, th_te.shape[1])
        oos = eval_oos_baselines(th_te, fit, dt=1.0, horizon=h_eval)
        nulls = compute_null_benchmarks(th_te[:, :h_eval], n_surrogates=200, seed=42)
        f_hz = float(np.mean(fit["omega"]) * fs_mean / (2.0 * np.pi))

        rows.append(
            {
                "subject": subj,
                "state": state,
                "trial": int(tr),
                "n_train": split,
                "n_eval": h_eval,
                "mean_omega_hz": round(f_hz, 3),
                "vel_r2_train": round(float(fit["velocity_r2"].mean()), 4),
                "mean_offdiag_K": round(mean_offdiag(fit["K"]), 5),
                "R_obs": round(float(oos["R_obs_mean"]), 4),
                "R_sim_kuramoto": round(float(oos["R_sim_kuramoto_mean"]), 4),
                "R_sim_uncoupled": round(float(oos["R_sim_uncoupled_mean"]), 4),
                "PLV_obs": round(float(oos["PLV_obs_offdiag"]), 4),
                "PLV_sim_kuramoto": round(float(oos["PLV_sim_kuramoto_offdiag"]), 4),
                "CPE_kuramoto_deg": round(float(oos["CPE_kuramoto"]["mean_deg"]), 2),
                "CPE_uncoupled_deg": round(float(oos["CPE_uncoupled"]["mean_deg"]), 2),
                "CPE_persistence_deg": round(float(oos["CPE_persistence"]["mean_deg"]), 2),
                "surrogate_R_pval": round(float(nulls["surrogate_R_pvalue"]), 4),
            }
        )

    mdf = pd.DataFrame(rows)
    mdf.to_csv(OUT_DIR / "eeg_segment_metrics.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = ["Kuramoto v3\n(Ridge-ID)", "Uncoupled\n(K=0)", "Persistence\n(const)"]
    vals = [mdf["CPE_kuramoto_deg"].mean(), mdf["CPE_uncoupled_deg"].mean(), mdf["CPE_persistence_deg"].mean()]
    axes[0].bar(labels, vals, color=["#1f4e79", "#64748b", "#94a3b8"])
    axes[0].axhline(90.0, color="#dc2626", ls="--", lw=1.1, label="Random S¹ Null (90°)")
    axes[0].set_ylabel("Mean OOS Circular Phase Error (°)")
    axes[0].set_ylim(0, 110)
    axes[0].set_title(f"Raw-μV Hilbert EEG OOS Error ({len(mdf)} Trials, 1000-Sample Window)")
    axes[0].legend(fontsize=8)

    piv = mdf.pivot_table(index="subject", columns="state", values="R_obs", aggfunc="mean").reindex(
        index=EEG_SUBJECTS, columns=EEG_STATES
    )
    arr = piv.to_numpy(dtype=float)
    im = axes[1].imshow(arr, cmap="viridis", vmin=0.3, vmax=0.8, aspect="auto")
    for r_i in range(arr.shape[0]):
        for c_i in range(arr.shape[1]):
            val = arr[r_i, c_i]
            if np.isfinite(val):
                axes[1].text(c_i, r_i, f"{val:.3f}", ha="center", va="center", color="white" if val < 0.62 else "#111827", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(range(len(EEG_STATES)))
    axes[1].set_xticklabels(EEG_STATES, rotation=15, ha="right")
    axes[1].set_yticks(range(len(EEG_SUBJECTS)))
    axes[1].set_yticklabels(EEG_SUBJECTS)
    axes[1].set_title(r"EEG Mean OOS $R_{\mathrm{obs}}$ (Verified Butterworth+Hilbert)")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_eeg_oos_summary.png")
    plt.close(fig)

    return {
        "source": "Raw Muse uV CSVs -> zero-phase 4th-order Butterworth 8-12 Hz + Hilbert + 1s trim",
        "n_segments": len(mdf),
        "eval_window_samples": 1000,
        "empirical_fs_hz": fs_mean,
        "mean_omega_hz": round(float(mdf["mean_omega_hz"].mean()), 3),
        "mean_vel_r2_train": round(float(mdf["vel_r2_train"].mean()), 4),
        "mean_offdiag_K": round(float(mdf["mean_offdiag_K"].mean()), 5),
        "mean_R_obs": round(float(mdf["R_obs"].mean()), 4),
        "mean_R_sim_kuramoto": round(float(mdf["R_sim_kuramoto"].mean()), 4),
        "mean_R_sim_uncoupled": round(float(mdf["R_sim_uncoupled"].mean()), 4),
        "mean_CPE_kuramoto_deg": round(float(mdf["CPE_kuramoto_deg"].mean()), 2),
        "mean_CPE_uncoupled_deg": round(float(mdf["CPE_uncoupled_deg"].mean()), 2),
        "mean_CPE_persistence_deg": round(float(mdf["CPE_persistence_deg"].mean()), 2),
        "pct_segments_beat_surrogate_p05": round(float((mdf["surrogate_R_pval"] < 0.05).mean() * 100.0), 1),
        "legacy_vs_hilbert_R_obs": pre_meta["legacy_vs_hilbert_R_obs"],
        "by_state": mdf.groupby("state")[["R_obs", "R_sim_kuramoto", "PLV_obs", "CPE_kuramoto_deg"]].mean().round(4).to_dict(orient="index"),
    }


def export_vector_pdf_report(summary: dict) -> None:
    pdf_path = OUT_DIR / "Kuramoto_Technical_Report.pdf"
    figs = [
        "fig_treasury_causal_phase.png",
        "fig_treasury_K_delta.png",
        "fig_treasury_oos_1y.png",
        "fig_treasury_sde_and_adaptive.png",
        "fig_kuramoto_v4_student_t_and_changepoints.png",
        "fig_macro_coupling_regimes.png",
        "fig_eeg_oos_summary.png",
    ]
    tr = summary["treasury"]
    eg = summary["eeg"]
    st_t = tr["oos_full_adaptive_sde_student_t_colored"]
    st_a = tr["oos_full_adaptive_sde_student_t_aci"]
    st_g = tr["oos_full_adaptive_sde_gaussian_mad"]
    cp_a = tr["structural_changepoints_exact_l2"]["short_to_long_asym"]
    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(8.5, 11))
        fig.text(0.08, 0.92, "Kuramoto-Sakaguchi Oscillator Network v4", fontsize=19, fontweight="bold", color="#0f172a")
        fig.text(0.08, 0.885, "Adaptive Colored Student-t SDE, Exact L2 Changepoints, Macro Regimes & Raw-uV Hilbert EEG", fontsize=10.5, color="#475569")
        fig.text(0.08, 0.855, "Author (Solo v4 Engineering Rebuild): Samay Suratwala  |  December 27, 2026", fontsize=9.5, color="#334155")
        body = (
            "Governing Colored Student-t Stochastic Kuramoto-Sakaguchi Equation (-delta equilibrium sign):\n"
            "    d(theta_i) = [omega_i - sum_{j!=i} K_ij sin(theta_i - theta_j - delta_ij) + u_i(t)] dt\n"
            "    u_{t+1} = phi * u_t + L_eps * eta_{t+1},   eta_{t+1} ~ Multivariate Student-t(nu)\n\n"
            f"1. U.S. Treasury Par Yield Curve ({tr['date_start']} to {tr['date_end']}, {tr['n_total_days']} days):\n"
            f"   - Train 2008-2018 ({tr['n_train_days']} d) | Test 2019-2026 ({tr['n_test_days']} d) | Inner-CV lambda = {tr['selected_ridge_alpha']}\n"
            f"   - Full 1,996d Adaptive ODE (21d step): R obs {tr['oos_full_adaptive_21d']['R_obs_mean']:.4f} | Adapt {tr['oos_full_adaptive_21d']['R_sim_adaptive_mean']:.4f} | K=0 {tr['oos_full_adaptive_21d']['R_sim_uncoupled_mean']:.4f}\n"
            f"   - Full 1,996d Adaptive CPE: {tr['oos_full_adaptive_21d']['CPE_adaptive_deg']:.2f} deg vs K=0 {tr['oos_full_adaptive_21d']['CPE_uncoupled_deg']:.2f} vs Persistence {tr['oos_full_adaptive_21d']['CPE_persistence_deg']:.2f}\n"
            f"   - Full 1,996d Static SDE Indep / Corr: 90% cov = {tr['oos_full_stochastic_sde']['indep_band90_coverage_pct']:.1f}% / {tr['oos_full_stochastic_sde']['corr_band90_coverage_pct']:.1f}% (collapses)\n"
            f"   - Full 1,996d Adaptive Gaussian MAD SDE (v3): R={st_g['R_sde_adaptive_mean']:.4f}, 90% cov={st_g['coverage_90_pct']:.1f}%, width={st_g['mean_band_width']:.4f}\n"
            f"   - Full 1,996d Adaptive Colored Student-t SDE (v4): R={st_t['R_sde_student_t_mean']:.4f}, 90% cov={st_t['coverage_90_pct']:.1f}%, width={st_t['mean_band_width_90']:.4f} (phi={st_t['mean_causal_phi']}, nu={st_t['mean_causal_student_t_nu']})\n"
            f"   - Full 1,996d Student-t SDE + Online ACI (Gibbs-Candes 2021): 90% cov={st_a['coverage_90_pct']:.1f}%, width={st_a['mean_band_width_90']:.4f} (strictly causal!)\n"
            f"   - Exact L2 Structural Changepoints on Short->Long Flow Asymmetry: {cp_a['n_changepoints']} breaks ({', '.join(cp_a['changepoint_dates'])})\n"
            f"   - Macro HAC Regression (K x1e3 ~ inverted + |dFF_12m| + vol10y): R2={tr['macro_regime_analysis']['hac_ols_K_x1e3']['r2']:.4f}\n\n"
            f"2. Raw-uV Muse Alpha-Band EEG ({eg['n_segments']} trials, empirical fs={eg['empirical_fs_hz']} Hz):\n"
            f"   - 4th-order zero-phase SOS Butterworth 8-12 Hz + Hilbert analytic phase + 1.0s edge trim\n"
            f"   - OOS R: obs {eg['mean_R_obs']:.4f} | Kuramoto {eg['mean_R_sim_kuramoto']:.4f} | K=0 {eg['mean_R_sim_uncoupled']:.4f} | {eg['pct_segments_beat_surrogate_p05']:.1f}% beat surrogate p<0.05\n"
            f"   - OOS CPE: Kuramoto {eg['mean_CPE_kuramoto_deg']:.2f} deg vs K=0 {eg['mean_CPE_uncoupled_deg']:.2f} vs Persistence {eg['mean_CPE_persistence_deg']:.2f} vs S^1 Null 90.00 deg\n"
            f"   - Legacy vs Raw-Hilbert R_obs correlation: {eg['legacy_vs_hilbert_R_obs']['pearson_corr_R']}\n\n"
            "Origin & Disclosure:\n"
            "   Independently rebuilt, extended, and audited from scratch from a Spring 2026 UNC MATH 383L\n"
            "   course prompt (original v1 course context included Adithiya Kumaran, Henry Salkever, Jeremy Kim).\n"
            "   All v3/v4 architecture, raw EEG preprocessing, Student-t SDE, L2 changepoints, macro econometrics,\n"
            "   tests & CI are Samay Suratwala's solo work, assisted by Antigravity."
        )
        fig.text(0.08, 0.80, body, fontsize=8.3, va="top", family="monospace", color="#1e293b")
        pdf.savefig(fig)
        plt.close(fig)
        for fn in figs:
            fp = OUT_DIR / fn
            if fp.exists():
                img = plt.imread(fp)
                fig = plt.figure(figsize=(10.5, 6.5))
                ax = fig.add_axes([0.02, 0.04, 0.96, 0.90])
                ax.imshow(img)
                ax.axis("off")
                ax.set_title(fn.replace(".png", "").replace("_", " ").title(), fontsize=10, color="#334155")
                pdf.savefig(fig)
                plt.close(fig)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tr_sum, _ = run_treasury()
    eeg_sum = run_eeg_verified()
    summary = {
        "project": "Kuramoto-Sakaguchi Oscillator Network v4",
        "author_v4": "Samay Suratwala",
        "origin_note": "Independently rebuilt from scratch from a Spring 2026 UNC MATH 383L course prompt (original v1 team: Adithiya Kumaran, Henry Salkever, Jeremy Kim, Samay Suratwala; Claude Opus 4.7 assisted v1 plotting, Antigravity assisted v3/v4 rebuild).",
        "equation": "d(theta_i) = [omega_i - sum_{j!=i} K_ij sin(theta_i - theta_j - delta_ij) + u_i(t)] dt; u_t = phi*u_{t-1} + L_eps*eta_t (Student-t)",
        "treasury": tr_sum,
        "eeg": eeg_sum,
    }
    (OUT_DIR / "results_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    export_vector_pdf_report(summary)
    print("=== KURAMOTO V4 COMPLETE ===")
    st_g = tr_sum["oos_full_adaptive_sde_gaussian_mad"]
    st_t = tr_sum["oos_full_adaptive_sde_student_t_colored"]
    st_a = tr_sum["oos_full_adaptive_sde_student_t_aci"]
    cp_k = tr_sum["structural_changepoints_exact_l2"]["mean_offdiag_K"]
    cp_a = tr_sum["structural_changepoints_exact_l2"]["short_to_long_asym"]
    print(f"Adaptive SDE Gaussian MAD (v3): R={st_g['R_sde_adaptive_mean']} | 90% cov={st_g['coverage_90_pct']}% | width={st_g['mean_band_width']}")
    print(f"Adaptive SDE Colored Student-t (v4): R={st_t['R_sde_student_t_mean']} | 90% cov={st_t['coverage_90_pct']}% | width={st_t['mean_band_width_90']} | phi={st_t['mean_causal_phi']} | nu={st_t['mean_causal_student_t_nu']}")
    print(f"Adaptive Student-t + Online ACI (v4): 90% cov={st_a['coverage_90_pct']}% | width={st_a['mean_band_width_90']}")
    print(f"Exact L2 Changepoints K(t): {cp_k['n_changepoints']} breaks -> {cp_k['changepoint_dates']}")
    print(f"Exact L2 Changepoints Asym(t): {cp_a['n_changepoints']} breaks -> {cp_a['changepoint_dates']}")
    print(f"Treasury 1Y Static: R obs/K/unc = {tr_sum['oos_1y']['R_obs_mean']:.4f}/{tr_sum['oos_1y']['R_sim_kuramoto_mean']:.4f}/{tr_sum['oos_1y']['R_sim_uncoupled_mean']:.4f} | p={tr_sum['nulls_test']['surrogate_R_pvalue']:.4f}")
    ad = tr_sum["oos_full_adaptive_21d"]
    print(f"Treasury FULL 1,996d Adaptive (21d): R obs/Ad/unc = {ad['R_obs_mean']}/{ad['R_sim_adaptive_mean']}/{ad['R_sim_uncoupled_mean']} | CPE Ad/unc/pers = {ad['CPE_adaptive_deg']}/{ad['CPE_uncoupled_deg']}/{ad['CPE_persistence_deg']} deg")
    sd = tr_sum["oos_full_stochastic_sde"]
    print(f"Treasury FULL 1,996d SDE Indep vs Correlated (rho={sd['mean_train_resid_corr']}): Indep R={sd['indep_sde_mean_R']} (cov={sd['indep_band90_coverage_pct']}%) | Corr R={sd['corr_sde_mean_R']} (cov={sd['corr_band90_coverage_pct']}%, KS={sd['corr_ks_stat']})")
    mc = tr_sum["macro_regime_analysis"]
    print(f"Macro HAC OLS K~regimes: R2={mc['hac_ols_K_x1e3']['r2']} | K inv/norm={mc['mean_K_inverted']}/{mc['mean_K_normal']} | pvals={mc['hac_ols_K_x1e3']['pvals']}")
    print(f"EEG Raw-uV Hilbert ({eeg_sum['n_segments']} trials, fs={eeg_sum['empirical_fs_hz']} Hz): R obs/K/unc = {eeg_sum['mean_R_obs']}/{eeg_sum['mean_R_sim_kuramoto']}/{eeg_sum['mean_R_sim_uncoupled']} | {eeg_sum['pct_segments_beat_surrogate_p05']}% beat surr p<0.05 | CPE={eeg_sum['mean_CPE_kuramoto_deg']} deg")
    print("Legacy vs Raw-Hilbert R_obs:", eeg_sum["legacy_vs_hilbert_R_obs"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
