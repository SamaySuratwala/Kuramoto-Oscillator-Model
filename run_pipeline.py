"""End-to-end reproducible Kuramoto Oscillator Model v2 pipeline.

Upgrades over v1:
  - Extends U.S. Treasury par yield curve through 2026 using official U.S. Treasury CSV archives.
  - Verified equilibrium sign convention: d(theta_i)/dt = omega_i - sum_j K_ij sin(theta_i - theta_j - delta_ij).
  - Strictly causal full-circle [-pi, pi) state-space phase extraction (zero centered smoothing / zero look-ahead).
  - Exact trigonometric Ridge system identification recovering directed (omega, K, delta) directly from d(theta)/dt.
  - Strict chronological train/test OOS evaluation with IDENTICAL obs/sim windows (Treasury 2008-2018 vs 2019-2026;
    EEG first 50% vs second 50% of each segment).
  - Analytical uniform nulls + 500 circular-shift surrogates (empirical p-values).
  - Explicit baselines: Modified Kuramoto vs Uncoupled Oscillators (K=0) vs Constant-Phase Persistence.
  - Rolling 2-year (504 trading day) causal coupling regime analysis across 2008-2026.
  - Corrected 252 trading days/year axes and t=0 rate reconstruction anchor.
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

from kuramoto_v2.core import (
    compute_null_benchmarks,
    eval_oos_baselines,
    extract_causal_yield_phase,
    fit_kuramoto_ridge,
    integrate_kuramoto,
    mean_offdiag,
    order_parameter,
    plv_matrix,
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
EEG_FS = 250.0
TRADING_DAYS_PER_YEAR = 252.0
TRAIN_END_DATE = "2018-12-31"

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 180,
        "font.size": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def load_treasury_extended() -> pd.DataFrame:
    """Merge historical rates_data.csv (2008-2023) with fresh 2024-2026 official U.S. Treasury CSVs."""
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
    merged = merged.loc[merged.index >= pd.Timestamp("2008-01-02"), MATURITY_LABELS].astype(float)
    merged = merged.dropna(how="any")
    return merged


def run_treasury() -> tuple[dict, pd.DataFrame]:
    rates = load_treasury_extended()
    phases_df = extract_causal_yield_phase(rates)
    rates_al = rates.reindex(phases_df.index)

    train_ph = phases_df.loc[:TRAIN_END_DATE]
    test_ph = phases_df.loc["2019-01-01":]
    train_nt = train_ph.to_numpy(dtype=np.float64).T
    test_nt = test_ph.to_numpy(dtype=np.float64).T

    # Cross-validate ridge_alpha on an inner split of TRAIN only (never touching test!)
    split_in = int(len(train_ph) * 0.70)
    in_tr = train_nt[:, :split_in]
    in_va = train_nt[:, split_in:]
    best_alpha, best_cpe = 1e-2, float("inf")
    alpha_grid = [1e-4, 1e-3, 1e-2, 5e-2, 0.2, 1.0, 5.0]
    cv_rows = []
    for alpha in alpha_grid:
        f_in = fit_kuramoto_ridge(in_tr, dt=1.0, ridge_alpha=alpha)
        ev_in = eval_oos_baselines(in_va, f_in, dt=1.0, horizon=252)
        c_deg = float(ev_in["CPE_kuramoto"]["mean_deg"])
        cv_rows.append({"ridge_alpha": alpha, "val_1y_cpe_deg": round(c_deg, 3), "mean_K": round(mean_offdiag(f_in["K"]), 5)})
        if c_deg < best_cpe:
            best_cpe = c_deg
            best_alpha = alpha

    fit_full_train = fit_kuramoto_ridge(train_nt, dt=1.0, ridge_alpha=best_alpha)
    fit_zero_delay = fit_kuramoto_ridge(train_nt, dt=1.0, ridge_alpha=best_alpha, force_zero_delay=True)

    # Strict OOS evaluation at BOTH 1-year (252 trading days) and full test window
    oos_1y = eval_oos_baselines(test_nt, fit_full_train, dt=1.0, horizon=252)
    oos_full = eval_oos_baselines(test_nt, fit_full_train, dt=1.0, horizon=None)
    oos_nodelay_1y = eval_oos_baselines(test_nt, fit_zero_delay, dt=1.0, horizon=252)
    nulls_test = compute_null_benchmarks(test_nt, n_surrogates=500, seed=42)

    # Rolling 2-year (504 trading days) causal coupling regime series across full panel
    win, step = 504, 21
    roll_dates, roll_K, roll_R, roll_plv = [], [], [], []
    all_nt = phases_df.to_numpy(dtype=np.float64).T
    for end_i in range(win, all_nt.shape[1], step):
        seg = all_nt[:, end_i - win : end_i]
        f_w = fit_kuramoto_ridge(seg, dt=1.0, ridge_alpha=best_alpha)
        roll_dates.append(phases_df.index[end_i - 1])
        roll_K.append(mean_offdiag(f_w["K"]))
        roll_R.append(float(order_parameter(seg).mean()))
        roll_plv.append(mean_offdiag(plv_matrix(seg)))
    regime_df = pd.DataFrame(
        {"date": roll_dates, "mean_offdiag_K": roll_K, "mean_R_obs": roll_R, "mean_PLV_obs": roll_plv}
    )

    # Yield reconstruction anchored cleanly at t=0 (ZERO jump artifact!)
    # Because phase = atan2(-z_v, z_x), z_x (bandpass cycle level) maps to cos(phase), NOT sin(phase).
    test_rates = rates_al.loc[test_ph.index]
    h_cmp = min(252, len(test_ph))
    sim_1y = integrate_kuramoto(
        test_nt[:, 0], fit_full_train["omega"], fit_full_train["K"], fit_full_train["delta"], n_steps=h_cmp
    )
    anchor_r = test_rates.iloc[0].to_numpy(dtype=np.float64)
    # Use ONLY train bandpass cycle std (never future test data or raw secular trend range!)
    tr_rates = rates_al.loc[train_ph.index]
    tr_cyc = tr_rates.ewm(span=20, adjust=False, min_periods=1).mean() - tr_rates.ewm(span=126, adjust=False, min_periods=1).mean()
    amp_tr = tr_cyc.std().to_numpy(dtype=np.float64)
    recon_1y = anchor_r[:, None] + amp_tr[:, None] * (np.cos(sim_1y) - np.cos(test_nt[:, 0:1]))

    # --- Figures ---
    # 1) Yield & causal full-circle phase (selected tenors)
    plot_cols = ["3 mo", "2 yr", "5 yr", "10 yr", "30 yr"]
    fig, axes = plt.subplots(len(plot_cols), 1, figsize=(11, 9.5), sharex=True)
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
            ax.set_title("U.S. Treasury Yields (2008–2026) vs. Causal Full-Circle Phase  |  Red Line = Train/Test Split")
            ax.legend(handles=[l1, l2], loc="upper left", fontsize=8)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_treasury_causal_phase.png")
    plt.close(fig)

    # 2) Directed K and delta matrices (Ridge-ID fit on train)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    im0 = axes[0].imshow(fit_full_train["K"], cmap="viridis", vmin=0)
    im1 = axes[1].imshow(fit_full_train["delta"], cmap="coolwarm", vmin=-np.pi, vmax=np.pi)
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

    # 3) Rolling 2-year coupling regime chart
    fig, ax1 = plt.subplots(figsize=(11, 4.2))
    ax1.plot(regime_df["date"], regime_df["mean_R_obs"], color="#1f4e79", lw=1.4, label=r"Rolling 2Y Mean $R_{\mathrm{obs}}$")
    ax1.axhline(nulls_test["surrogate_R_p95"], color="#64748b", ls=":", lw=1.0, label="Surrogate p95 R")
    ax1.set_ylabel(r"Order parameter $R$", color="#1f4e79")
    ax1.set_ylim(0, 1.05)
    ax2 = ax1.twinx()
    ax2.plot(regime_df["date"], regime_df["mean_offdiag_K"], color="#dc2626", lw=1.2, alpha=0.85, label=r"Mean off-diag $K_{ij}$ (rad/day)")
    ax2.set_ylabel(r"Mean $K_{ij}$ (rad/day)", color="#dc2626")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=8)
    ax1.set_title("Time-Varying Treasury Synchronization & Directed Coupling (Causal 504-Trading-Day Window)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_treasury_regime_coupling.png")
    plt.close(fig)

    # 4) OOS 1-year anchored order parameter & rate reconstruction
    yrs = np.arange(h_cmp) / TRADING_DAYS_PER_YEAR
    sim_unc = integrate_kuramoto(
        test_nt[:, 0], fit_full_train["omega"], np.zeros((10, 10)), np.zeros((10, 10)), n_steps=h_cmp
    )
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)
    axes[0].plot(yrs, order_parameter(test_nt[:, :h_cmp]), lw=1.3, label="Observed (Test)")
    axes[0].plot(yrs, order_parameter(sim_1y), lw=1.3, label="Kuramoto v2 (Ridge-ID)")
    axes[0].plot(yrs, order_parameter(sim_unc), lw=1.0, ls="--", label="Uncoupled (K=0)")
    axes[0].axhline(nulls_test["uniform_full_circle_R_mean"], color="#94a3b8", ls=":", label="Uniform S¹ Null")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Order parameter R")
    axes[0].set_title("Strict Out-of-Sample First Trading Year (2019): Synchronization & Anchored 10Y Yield")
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

    summary = {
        "n_total_days": len(rates),
        "date_start": str(rates.index.min().date()),
        "date_end": str(rates.index.max().date()),
        "n_phase_days": len(phases_df),
        "n_train_days": len(train_ph),
        "n_test_days": len(test_ph),
        "train_end": str(train_ph.index.max().date()),
        "test_start": str(test_ph.index.min().date()),
        "selected_ridge_alpha": float(best_alpha),
        "cv_grid": cv_rows,
        "train_fit": {
            "omega_rad_per_day": {lab: float(v) for lab, v in zip(MATURITY_LABELS, fit_full_train["omega"])},
            "mean_offdiag_K": mean_offdiag(fit_full_train["K"]),
            "mean_abs_offdiag_delta_rad": mean_offdiag(np.abs(fit_full_train["delta"])),
            "velocity_r2_by_tenor": {lab: float(v) for lab, v in zip(MATURITY_LABELS, fit_full_train["velocity_r2"])},
            "velocity_r2_mean": float(fit_full_train["velocity_r2"].mean()),
        },
        "oos_1y": oos_1y,
        "oos_1y_zero_delay": oos_nodelay_1y,
        "oos_full_test": oos_full,
        "nulls_test": nulls_test,
        "regime_summary": {
            "min_K": float(regime_df["mean_offdiag_K"].min()),
            "max_K": float(regime_df["mean_offdiag_K"].max()),
            "max_K_date": str(regime_df.loc[regime_df["mean_offdiag_K"].idxmax(), "date"].date()),
            "min_R": float(regime_df["mean_R_obs"].min()),
            "max_R": float(regime_df["mean_R_obs"].max()),
        },
    }
    regime_df.to_csv(OUT_DIR / "treasury_regime_coupling.csv", index=False)
    return summary, regime_df


def run_eeg() -> dict:
    """Strict 50/50 chronological OOS evaluation on all 23 EEG segments with MATCHING obs/sim windows."""
    rows = []
    for subj in EEG_SUBJECTS:
        df = pd.read_csv(DATA_DIR / f"subject{subj}_alpha_phase.csv")
        for state in EEG_STATES:
            trials = sorted(df.loc[df["state"] == state, "trial"].unique())
            for tr in trials:
                seg = df[(df["state"] == state) & (df["trial"] == tr)].sort_values("timestamps")
                if len(seg) < 400:
                    continue
                th_all = seg[EEG_PHASE_COLS].to_numpy(dtype=np.float64).T
                split = th_all.shape[1] // 2
                th_tr, th_te = th_all[:, :split], th_all[:, split:]

                fit = fit_kuramoto_ridge(th_tr, dt=1.0, ridge_alpha=1e-2)
                h_eval = min(1000, th_te.shape[1])
                oos = eval_oos_baselines(th_te, fit, dt=1.0, horizon=h_eval)
                nulls = compute_null_benchmarks(th_te[:, :h_eval], n_surrogates=200, seed=42)
                # Empirical frequency in Hz from wrap-safe omega
                f_hz = float(np.mean(fit["omega"]) * EEG_FS / (2.0 * np.pi))

                rows.append(
                    {
                        "subject": subj,
                        "state": state,
                        "trial": int(tr),
                        "n_train": int(split),
                        "n_eval": int(h_eval),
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
                        "surrogate_R_p95": round(float(nulls["surrogate_R_p95"]), 4),
                        "surrogate_R_pval": round(float(nulls["surrogate_R_pvalue"]), 4),
                    }
                )

    mdf = pd.DataFrame(rows)
    mdf.to_csv(OUT_DIR / "eeg_segment_metrics.csv", index=False)

    # Summary plot: OOS CPE comparison (Kuramoto vs Uncoupled vs Persistence vs 90 deg Null)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = ["Kuramoto v2\n(Ridge-ID)", "Uncoupled\n(K=0)", "Persistence\n(const)"]
    vals = [mdf["CPE_kuramoto_deg"].mean(), mdf["CPE_uncoupled_deg"].mean(), mdf["CPE_persistence_deg"].mean()]
    axes[0].bar(labels, vals, color=["#1f4e79", "#64748b", "#94a3b8"])
    axes[0].axhline(90.0, color="#dc2626", ls="--", lw=1.1, label="Random S¹ Null (90°)")
    axes[0].set_ylabel("Mean OOS Circular Phase Error (°)")
    axes[0].set_ylim(0, 110)
    axes[0].set_title(f"EEG OOS Trajectory Error ({len(mdf)} Segments, Matched Window)")
    axes[0].legend(fontsize=8)

    piv = mdf.pivot_table(index="subject", columns="state", values="R_obs", aggfunc="mean").reindex(
        index=EEG_SUBJECTS, columns=EEG_STATES
    )
    piv_arr = piv.to_numpy(dtype=float)
    im = axes[1].imshow(piv_arr, cmap="viridis", vmin=0.3, vmax=0.8, aspect="auto")
    for r_i in range(piv_arr.shape[0]):
        for c_i in range(piv_arr.shape[1]):
            val = piv_arr[r_i, c_i]
            if np.isfinite(val):
                axes[1].text(c_i, r_i, f"{val:.3f}", ha="center", va="center", color="white" if val < 0.62 else "#111827", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(range(len(EEG_STATES)))
    axes[1].set_xticklabels(EEG_STATES, rotation=15, ha="right")
    axes[1].set_yticks(range(len(EEG_SUBJECTS)))
    axes[1].set_yticklabels(EEG_SUBJECTS)
    axes[1].set_title(r"EEG Mean OOS $R_{\mathrm{obs}}$ (1000-Sample Eval Window)")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_eeg_oos_summary.png")
    plt.close(fig)

    return {
        "n_segments": len(mdf),
        "eval_window_samples": 1000,
        "fs_hz": EEG_FS,
        "mean_omega_hz": float(mdf["mean_omega_hz"].mean()),
        "mean_vel_r2_train": float(mdf["vel_r2_train"].mean()),
        "mean_offdiag_K": float(mdf["mean_offdiag_K"].mean()),
        "mean_R_obs": float(mdf["R_obs"].mean()),
        "mean_R_sim_kuramoto": float(mdf["R_sim_kuramoto"].mean()),
        "mean_R_sim_uncoupled": float(mdf["R_sim_uncoupled"].mean()),
        "mean_PLV_obs": float(mdf["PLV_obs"].mean()),
        "mean_PLV_sim_kuramoto": float(mdf["PLV_sim_kuramoto"].mean()),
        "mean_CPE_kuramoto_deg": float(mdf["CPE_kuramoto_deg"].mean()),
        "mean_CPE_uncoupled_deg": float(mdf["CPE_uncoupled_deg"].mean()),
        "mean_CPE_persistence_deg": float(mdf["CPE_persistence_deg"].mean()),
        "pct_segments_beat_surrogate_p05": float((mdf["surrogate_R_pval"] < 0.05).mean() * 100.0),
        "mean_uniform_S1_R_null_N4": 0.4497,
        "by_state": mdf.groupby("state")[["R_obs", "R_sim_kuramoto", "PLV_obs", "CPE_kuramoto_deg"]].mean().round(4).to_dict(orient="index"),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tr_sum, _ = run_treasury()
    eeg_sum = run_eeg()
    summary = {
        "project": "Kuramoto Oscillator Model v2",
        "author": "Samay Suratwala",
        "original_course_team": ["Adithiya Kumaran", "Henry Salkever", "Jeremy Kim", "Samay Suratwala"],
        "ai_disclosure": "Claude Opus 4.7 assisted plotting/EEG cleaning in the original Spring 2026 MATH 383L project; Antigravity assisted this v2 mathematical audit & refactor.",
        "equation": "d(theta_i)/dt = omega_i - sum_{j!=i} K_ij sin(theta_i - theta_j - delta_ij)",
        "method_notes": {
            "yield_cycle_projection": "phase = atan2(-z_v, z_x), so bandpass cycle projection uses cos(theta) scaled by train-only bandpass cycle std (never secular half-range or future test data).",
            "zero_delay_uncoupled_baseline": "oos_1y_zero_delay refits omega_i jointly with K_ij sin(theta_j - theta_i) (no cos terms), so its uncoupled K=0 baseline uses that zero-delay model's omega_i rather than the full delayed model's omega_i.",
        },
        "treasury": tr_sum,
        "eeg": eeg_sum,
    }
    (OUT_DIR / "results_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== KURAMOTO V2 COMPLETE ===")
    print(f"Treasury: {tr_sum['date_start']}..{tr_sum['date_end']} ({tr_sum['n_total_days']} d) | alpha={tr_sum['selected_ridge_alpha']}")
    print(f"  Train vel R2 mean: {tr_sum['train_fit']['velocity_r2_mean']:.4f} | mean K: {tr_sum['train_fit']['mean_offdiag_K']:.5f}")
    print(f"  OOS 1Y R obs/K/unc: {tr_sum['oos_1y']['R_obs_mean']:.4f} / {tr_sum['oos_1y']['R_sim_kuramoto_mean']:.4f} / {tr_sum['oos_1y']['R_sim_uncoupled_mean']:.4f} (surr p={tr_sum['nulls_test']['surrogate_R_pvalue']:.4f})")
    print(f"  OOS 1Y CPE deg (K / unc / pers / null): {tr_sum['oos_1y']['CPE_kuramoto']['mean_deg']:.2f} / {tr_sum['oos_1y']['CPE_uncoupled']['mean_deg']:.2f} / {tr_sum['oos_1y']['CPE_persistence']['mean_deg']:.2f} / 90.00")
    print(f"  OOS Full CPE deg (K / unc / pers): {tr_sum['oos_full_test']['CPE_kuramoto']['mean_deg']:.2f} / {tr_sum['oos_full_test']['CPE_uncoupled']['mean_deg']:.2f} / {tr_sum['oos_full_test']['CPE_persistence']['mean_deg']:.2f}")
    print(f"  Regime K range: {tr_sum['regime_summary']['min_K']:.5f} .. {tr_sum['regime_summary']['max_K']:.5f} (peak {tr_sum['regime_summary']['max_K_date']})")
    print(f"EEG ({eeg_sum['n_segments']} segs, 50/50 split, 1000-sample matched eval):")
    print(f"  Train vel R2 mean: {eeg_sum['mean_vel_r2_train']:.4f} | mean f: {eeg_sum['mean_omega_hz']:.2f} Hz | mean K: {eeg_sum['mean_offdiag_K']:.5f}")
    print(f"  OOS R obs/K/unc: {eeg_sum['mean_R_obs']:.4f} / {eeg_sum['mean_R_sim_kuramoto']:.4f} / {eeg_sum['mean_R_sim_uncoupled']:.4f} | % beat surr p<0.05: {eeg_sum['pct_segments_beat_surrogate_p05']:.1f}%")
    print(f"  OOS CPE deg (K / unc / pers / null): {eeg_sum['mean_CPE_kuramoto_deg']:.2f} / {eeg_sum['mean_CPE_uncoupled_deg']:.2f} / {eeg_sum['mean_CPE_persistence_deg']:.2f} / 90.00")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
