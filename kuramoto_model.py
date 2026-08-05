"""
Kuramoto Oscillator Model
=========================
Local, non-interactive research pipeline applying a modified Kuramoto model
to (1) US Treasury constant-maturity yields and (2) pre-extracted EEG alpha
phases (Muse headset, four channels).

Author: Samay Suratwala
Copyright (c) 2026 Samay Suratwala
License: MIT

Outputs (written under ./output/ relative to this script):
  - PNG figures
  - results_summary.json
  - eeg_segment_metrics.csv
  - Console summary of key metrics

Run:
  python kuramoto_model.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive; required for headless / script runs

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks
from scipy.stats import circmean

# =============================================================================
# Paths (relative to this script — change only if you reorganize the repo)
# =============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR  # CSVs colocated with this script (project root)
OUTPUT_DIR = SCRIPT_DIR / "output"

RATES_CSV = "rates_data.csv"
EEG_FILE_TEMPLATE = "subject{subject}_alpha_phase.csv"  # a, b, c, d

# =============================================================================
# Treasury constants (must match rates_data.csv)
# =============================================================================
# No 1-month column in the provided CSV.
MATURITY_LABELS = [
    "3 mo",
    "6 mo",
    "1 yr",
    "2 yr",
    "3 yr",
    "5 yr",
    "7 yr",
    "10 yr",
    "20 yr",
    "30 yr",
]
MATURITY_YEARS = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0])

RATES_START_DATE = "2008-01-01"  # post-crisis window used for estimation
SMOOTH_WINDOW = 90  # rolling-mean window (trading days)
PEAK_DISTANCE = 180  # minimum samples between peaks/troughs
PROMINENCE_FACTOR = 0.3  # peak prominence as fraction of series std
COUPLING_SCALE = 0.01  # scales residual-correlation K so phases do not lock instantly
RATES_SIM_DAYS = 5_000  # forward simulation length (days); keep moderate for speed
RATES_T_EVAL_N = 5_000
RATES_SOLVER = "Radau"
RATES_PLOT_MATURITIES = ["3 mo", "2 yr", "5 yr", "10 yr", "30 yr"]

# =============================================================================
# EEG constants (must match subject*_alpha_phase.csv)
# =============================================================================
EEG_FS = 250.0  # measured median sampling rate on provided CSVs (not 256)
EEG_CHANNELS = ["TP9", "AF7", "AF8", "TP10"]
EEG_PHASE_COLS = [f"{ch}_phase" for ch in EEG_CHANNELS]
EEG_SUBJECTS = ["a", "b", "c", "d"]
EEG_STATES = ["concentrating", "neutral", "relaxed"]

# Placeholder detailed segment — change if you prefer another cell of the design.
DETAILED_SUBJECT = "a"
DETAILED_STATE = "concentrating"
DETAILED_TRIAL = 1

# Simulation length for the detailed segment (samples). Compared against the
# first EEG_COMPARE_SAMPLES of the observed trial when computing trajectory error.
EEG_SIM_SAMPLES = 3_000
EEG_COMPARE_SAMPLES = 3_000
EEG_SOLVER = "RK45"
EEG_PLV_SCALE = 0.05  # scale observed PLV into coupling strengths for the ODE

# =============================================================================
# Global plotting style
# =============================================================================
plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
    }
)


# =============================================================================
# Core model and circular statistics
# =============================================================================
def kuramoto_deriv(t: float, theta: np.ndarray, omega: np.ndarray, K: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """
    Modified Kuramoto ODE with non-uniform coupling and pairwise phase delays:

        dθ_i / dt = ω_i - sum_j K_ij * sin(θ_i - θ_j + δ_ij)

    Self-coupling (diagonal of K) should be zeroed by the caller.
    """
    phase_diff = theta[:, None] - theta[None, :]
    coupling = K * np.sin(phase_diff + delta)
    return omega - coupling.sum(axis=1)


def wrap_to_pi(x: np.ndarray) -> np.ndarray:
    """Wrap angles to (-π, π]."""
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def order_parameter(theta: np.ndarray) -> np.ndarray:
    """
    Kuramoto order parameter R(t) = | (1/N) sum_j exp(i θ_j(t)) |.

    Parameters
    ----------
    theta : array, shape (N, T) or (N,)
    """
    if theta.ndim == 1:
        return float(np.abs(np.mean(np.exp(1j * theta))))
    return np.abs(np.mean(np.exp(1j * theta), axis=0))


def phase_locking_value(phase_df: pd.DataFrame) -> pd.DataFrame:
    """Pairwise PLV: | mean exp(i (θ_i - θ_j)) | over time."""
    cols = list(phase_df.columns)
    K = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for i in cols:
        for j in cols:
            common = phase_df[[i, j]].dropna()
            diff = common[i].values - common[j].values
            K.loc[i, j] = float(np.abs(np.mean(np.exp(1j * diff))))
    return K


def estimate_phase_delays(phase_df: pd.DataFrame) -> pd.DataFrame:
    """Pairwise circular mean of (θ_i - θ_j)."""
    cols = list(phase_df.columns)
    delta = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for i in cols:
        for j in cols:
            common = phase_df[[i, j]].dropna()
            diff = common[i].values - common[j].values
            delta.loc[i, j] = float(circmean(diff, low=-np.pi, high=np.pi))
    return delta


def circular_phase_error(theta_obs: np.ndarray, theta_sim: np.ndarray) -> dict:
    """
    Trajectory mismatch on the circle.

    theta_* : shape (N, T), aligned in time.

    Returns mean absolute circular distance (radians and degrees), and per-oscillator means.
    """
    if theta_obs.shape != theta_sim.shape:
        raise ValueError(f"shape mismatch: obs {theta_obs.shape} vs sim {theta_sim.shape}")
    err = np.abs(wrap_to_pi(theta_sim - theta_obs))  # (N, T)
    per_osc = err.mean(axis=1)
    mean_rad = float(err.mean())
    return {
        "mean_abs_circ_error_rad": mean_rad,
        "mean_abs_circ_error_deg": float(np.degrees(mean_rad)),
        "per_oscillator_mean_rad": per_osc.tolist(),
    }


def zero_diagonal(M: np.ndarray) -> np.ndarray:
    out = np.array(M, dtype=float, copy=True)
    np.fill_diagonal(out, 0.0)
    return out


def mean_offdiag(M: np.ndarray) -> float:
    n = M.shape[0]
    if n < 2:
        return float("nan")
    mask = ~np.eye(n, dtype=bool)
    return float(M[mask].mean())


# =============================================================================
# Treasury: phase extraction and parameter estimation
# =============================================================================
def extract_phase_from_peaks(
    series: pd.Series,
    window: int = SMOOTH_WINDOW,
    prominence_factor: float = PROMINENCE_FACTOR,
    peak_distance: int = PEAK_DISTANCE,
) -> pd.Series:
    """
    Map a rate series to a phase in [-π/2, π/2] by linear interpolation between
    peaks (π/2) and troughs (−π/2) of a centered rolling mean.
    """
    s = series.rolling(window=window, center=True).mean().dropna()
    x = s.values
    if len(x) < peak_distance * 2:
        return pd.Series(np.nan, index=s.index)

    std = float(x.std())
    if std == 0.0 or not np.isfinite(std):
        return pd.Series(np.nan, index=s.index)

    prom = prominence_factor * std
    peaks, _ = find_peaks(x, prominence=prom, distance=peak_distance)
    troughs, _ = find_peaks(-x, prominence=prom, distance=peak_distance)

    turning_points = sorted(
        [(int(i), "peak") for i in peaks] + [(int(i), "trough") for i in troughs],
        key=lambda tp: tp[0],
    )
    if not turning_points:
        return pd.Series(np.nan, index=s.index)

    # Artificial endpoints so the phase covers the full smoothed series.
    first_idx, first_label = turning_points[0]
    if first_idx > 0:
        turning_points.insert(0, (0, "trough" if first_label == "peak" else "peak"))
    last_idx, last_label = turning_points[-1]
    if last_idx < len(x) - 1:
        turning_points.append((len(x) - 1, "trough" if last_label == "peak" else "peak"))

    phase = np.full(len(x), np.nan)
    phase_map = {"trough": -np.pi / 2, "peak": np.pi / 2}
    for k in range(len(turning_points) - 1):
        i0, lbl0 = turning_points[k]
        i1, lbl1 = turning_points[k + 1]
        # Only interpolate peak↔trough segments; skip peak-peak / trough-trough.
        if lbl0 == lbl1:
            continue
        phase[i0 : i1 + 1] = np.linspace(phase_map[lbl0], phase_map[lbl1], i1 - i0 + 1)

    return pd.Series(phase, index=s.index)


def estimate_omega_from_phases(phase_df: pd.DataFrame) -> pd.Series:
    """Mean phase increment per time step (radians / day for daily data)."""
    return phase_df.diff().mean()


def estimate_coupling_residual(rate_df: pd.DataFrame, scale: float = COUPLING_SCALE) -> pd.DataFrame:
    """
    Coupling from residual rate-change correlations after removing the common
    (parallel-shift) component. Negative correlations are clipped to 0; diagonal
    left as estimated (caller zeros it for the ODE).
    """
    rate_changes = rate_df.diff()
    common = rate_changes.mean(axis=1)
    idiosyncratic = rate_changes.subtract(common, axis=0)
    corr = idiosyncratic.corr().clip(lower=0.0)
    return corr * scale


def load_treasury_data() -> pd.DataFrame:
    path = DATA_DIR / RATES_CSV
    if not path.exists():
        raise FileNotFoundError(f"Missing rates file: {path}")
    df = pd.read_csv(path)
    # Drop junk index column if present.
    df = df.loc[:, ~df.columns.str.contains(r"^Unnamed")]
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    df = df.loc[df.index > pd.Timestamp(RATES_START_DATE)]
    missing = [c for c in MATURITY_LABELS if c not in df.columns]
    if missing:
        raise ValueError(f"rates CSV missing expected columns: {missing}")
    return df[MATURITY_LABELS].astype(float)


def run_treasury_pipeline(summary: dict) -> None:
    print("\n" + "=" * 72)
    print("TREASURY YIELD PIPELINE")
    print("=" * 72)

    rates = load_treasury_data()
    print(f"  Loaded {len(rates)} daily rows after {RATES_START_DATE}")
    print(f"  Date range: {rates.index.min().date()} → {rates.index.max().date()}")
    print(f"  Maturities: {list(rates.columns)}")

    # Anchor levels = last observed row (data-driven; not a hard-coded snapshot).
    current_rates = rates.iloc[-1].values.astype(float)
    print(f"  Anchor rates (last row {rates.index[-1].date()}):")
    for lab, val in zip(MATURITY_LABELS, current_rates):
        print(f"    {lab:>5s}: {val:6.2f}%")

    phases = pd.DataFrame(
        {col: extract_phase_from_peaks(rates[col]) for col in MATURITY_LABELS}
    )
    # Align to common index where all maturities have phase.
    phases_aligned = phases.dropna(how="any")
    rates_aligned = rates.reindex(phases_aligned.index)

    omega = estimate_omega_from_phases(phases_aligned)
    K_df = estimate_coupling_residual(rates_aligned, scale=COUPLING_SCALE)
    delta_df = estimate_phase_delays(phases_aligned)

    omega_arr = omega.values.astype(float)
    K_arr = zero_diagonal(K_df.values.astype(float))
    delta_arr = delta_df.values.astype(float)
    # Self-delay is irrelevant once K_ii = 0; set δ_ii = 0 for cleanliness.
    np.fill_diagonal(delta_arr, 0.0)

    n = len(MATURITY_LABELS)
    theta0 = phases_aligned.iloc[-1].values.astype(float)

    print(f"  Phase samples (fully aligned): {len(phases_aligned)}")
    print(f"  ω (rad/day): {np.array2string(omega_arr, precision=6)}")
    print(f"  mean off-diagonal K: {mean_offdiag(K_arr):.6f}")
    print(f"  mean |off-diagonal δ|: {mean_offdiag(np.abs(delta_arr)):.6f} rad")

    t_span = (0.0, float(RATES_SIM_DAYS))
    t_eval = np.linspace(t_span[0], t_span[1], RATES_T_EVAL_N)
    sol = solve_ivp(
        kuramoto_deriv,
        t_span,
        theta0,
        t_eval=t_eval,
        args=(omega_arr, K_arr, delta_arr),
        method=RATES_SOLVER,
        rtol=1e-6,
        atol=1e-8,
    )
    if not sol.success:
        print(f"  WARNING: solve_ivp message: {sol.message}")

    # Half-range amplitudes from the smoothed series (for optional rate reconstruction).
    amp = np.array(
        [
            (
                rates[col].rolling(SMOOTH_WINDOW, center=True).mean().dropna().max()
                - rates[col].rolling(SMOOTH_WINDOW, center=True).mean().dropna().min()
            )
            / 2.0
            for col in MATURITY_LABELS
        ],
        dtype=float,
    )
    predicted_rates = current_rates[:, None] + amp[:, None] * np.sin(sol.y)

    # Observed order parameter on historical phases; simulated on sol.y.
    R_obs = order_parameter(phases_aligned.values.T)
    R_sim = order_parameter(sol.y)

    # Circular phase error: re-simulate over the *historical* sample length from the
    # first observed phase vector, then compare to observed phases (model-data mismatch).
    n_hist = len(phases_aligned)
    t_hist = np.arange(n_hist, dtype=float)
    sol_hist = solve_ivp(
        kuramoto_deriv,
        (0.0, float(n_hist - 1)),
        phases_aligned.iloc[0].values.astype(float),
        t_eval=t_hist,
        args=(omega_arr, K_arr, delta_arr),
        method=RATES_SOLVER,
        rtol=1e-6,
        atol=1e-8,
    )
    cpe = circular_phase_error(phases_aligned.values.T, sol_hist.y)
    plv_obs = phase_locking_value(phases_aligned)
    plv_sim = phase_locking_value(pd.DataFrame(sol_hist.y.T, columns=MATURITY_LABELS))

    print(f"  R_obs mean / std: {R_obs.mean():.4f} / {R_obs.std():.4f}")
    print(f"  R_sim mean / std (forward): {R_sim.mean():.4f} / {R_sim.std():.4f}")
    print(
        f"  Circular phase error (hist re-sim vs obs): "
        f"{cpe['mean_abs_circ_error_rad']:.4f} rad "
        f"({cpe['mean_abs_circ_error_deg']:.2f} deg)"
    )
    print(f"  Mean off-diag PLV obs / hist-sim: {mean_offdiag(plv_obs.values):.4f} / {mean_offdiag(plv_sim.values):.4f}")

    summary["treasury"] = {
        "n_days_post_filter": int(len(rates)),
        "date_start": str(rates.index.min().date()),
        "date_end": str(rates.index.max().date()),
        "n_phase_samples_aligned": int(len(phases_aligned)),
        "maturities": MATURITY_LABELS,
        "anchor_date": str(rates.index[-1].date()),
        "anchor_rates_pct": {lab: float(v) for lab, v in zip(MATURITY_LABELS, current_rates)},
        "omega_rad_per_day": {lab: float(v) for lab, v in zip(MATURITY_LABELS, omega_arr)},
        "mean_offdiag_K": mean_offdiag(K_arr),
        "mean_abs_offdiag_delta_rad": mean_offdiag(np.abs(delta_arr)),
        "K_matrix": K_df.round(6).to_dict(),
        "delta_matrix_rad": delta_df.round(6).to_dict(),
        "R_obs_mean": float(R_obs.mean()),
        "R_obs_std": float(R_obs.std()),
        "R_sim_forward_mean": float(R_sim.mean()),
        "R_sim_forward_std": float(R_sim.std()),
        "R_hist_sim_mean": float(order_parameter(sol_hist.y).mean()),
        "circular_phase_error": cpe,
        "plv_obs_mean_offdiag": mean_offdiag(plv_obs.values.astype(float)),
        "plv_hist_sim_mean_offdiag": mean_offdiag(plv_sim.values.astype(float)),
        "smooth_window_days": SMOOTH_WINDOW,
        "peak_distance": PEAK_DISTANCE,
        "coupling_scale": COUPLING_SCALE,
        "sim_days_forward": RATES_SIM_DAYS,
        "solver": RATES_SOLVER,
        "solve_success_forward": bool(sol.success),
        "solve_success_hist": bool(sol_hist.success),
    }

    # --- Figures ---
    # 1) Rate vs extracted phase
    plot_cols = [m for m in RATES_PLOT_MATURITIES if m in rates.columns]
    fig, axes = plt.subplots(len(plot_cols), 1, figsize=(12, 2.4 * len(plot_cols)), sharex=True)
    if len(plot_cols) == 1:
        axes = [axes]
    for ax, col in zip(axes, plot_cols):
        ax2 = ax.twinx()
        l1, = ax.plot(rates.index, rates[col], color="steelblue", lw=1.0, label=f"{col} rate")
        l2, = ax2.plot(phases[col].index, phases[col], color="darkorange", lw=0.9, alpha=0.85, label="phase")
        ax2.axhline(np.pi / 2, color="green", ls="--", alpha=0.35)
        ax2.axhline(-np.pi / 2, color="red", ls="--", alpha=0.35)
        ax2.set_ylim(-np.pi, np.pi)
        ax2.set_yticks([-np.pi / 2, 0, np.pi / 2])
        ax2.set_yticklabels([r"$-\pi/2$", "0", r"$\pi/2$"])
        ax.set_ylabel(f"{col} (%)", color="steelblue")
        ax2.set_ylabel("phase (rad)", color="darkorange")
        ax.set_title(f"{col}: observed yield vs peak–trough phase")
        ax.legend(handles=[l1, l2], loc="upper left", fontsize=8)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("date")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_treasury_rate_vs_phase.png")
    plt.close(fig)

    # 2) Forward predicted rates
    fig, ax = plt.subplots(figsize=(12, 4.5))
    years = sol.t / 365.25
    for i, col in enumerate(MATURITY_LABELS):
        ax.plot(years, predicted_rates[i], label=col, lw=1.0)
    ax.set_xlabel("time (years from anchor)")
    ax.set_ylabel("rate (%)")
    ax.set_title("Forward rate reconstruction from simulated phases (illustrative)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_treasury_forward_rates.png")
    plt.close(fig)

    # 3) Order parameter obs vs hist-sim
    fig, ax = plt.subplots(figsize=(12, 3.8))
    t_years = np.arange(n_hist) / 365.25
    ax.plot(t_years, R_obs, label=r"$R(t)$ observed phases", lw=1.2)
    ax.plot(t_years, order_parameter(sol_hist.y), label=r"$R(t)$ constant-param re-sim", lw=1.2, alpha=0.9)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("time (years from phase start)")
    ax.set_ylabel(r"order parameter $R$")
    ax.set_title("Treasury: synchronization statistic — observed vs constant-parameter model")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_treasury_order_parameter.png")
    plt.close(fig)

    # 4) Coupling matrix heatmap
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    im0 = axes[0].imshow(K_arr, cmap="viridis", vmin=0)
    axes[0].set_xticks(range(n))
    axes[0].set_yticks(range(n))
    axes[0].set_xticklabels(MATURITY_LABELS, rotation=45, ha="right", fontsize=8)
    axes[0].set_yticklabels(MATURITY_LABELS, fontsize=8)
    axes[0].set_title(r"Coupling $K_{ij}$ (residual corr × scale)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)
    im1 = axes[1].imshow(delta_arr, cmap="coolwarm", vmin=-np.pi, vmax=np.pi)
    axes[1].set_xticks(range(n))
    axes[1].set_yticks(range(n))
    axes[1].set_xticklabels(MATURITY_LABELS, rotation=45, ha="right", fontsize=8)
    axes[1].set_yticklabels(MATURITY_LABELS, fontsize=8)
    axes[1].set_title(r"Phase delay $\delta_{ij}$ (rad)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)
    fig.suptitle("Treasury estimated interaction matrices", y=1.02)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_treasury_K_delta.png", bbox_inches="tight")
    plt.close(fig)

    print("  Saved: fig_treasury_rate_vs_phase.png, fig_treasury_forward_rates.png,")
    print("         fig_treasury_order_parameter.png, fig_treasury_K_delta.png")


# =============================================================================
# EEG pipeline
# =============================================================================
def load_eeg_subject(subject: str) -> pd.DataFrame:
    path = DATA_DIR / EEG_FILE_TEMPLATE.format(subject=subject)
    if not path.exists():
        raise FileNotFoundError(f"Missing EEG file: {path}")
    df = pd.read_csv(path)
    expected = {"timestamps", "state", "trial", *EEG_PHASE_COLS}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
    return df


def segment_eeg(df: pd.DataFrame, state: str, trial: int) -> pd.DataFrame | None:
    seg = df[(df["state"] == state) & (df["trial"] == trial)].copy()
    if seg.empty:
        return None
    seg = seg.sort_values("timestamps")
    return seg


def phases_from_segment(seg: pd.DataFrame) -> pd.DataFrame:
    phases = seg[EEG_PHASE_COLS].copy()
    phases.columns = EEG_CHANNELS
    return phases.reset_index(drop=True)


def fit_eeg_params(phases: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Estimate ω, K (scaled PLV), δ from a wrapped phase table."""
    unwrapped = pd.DataFrame(np.unwrap(phases.values, axis=0), columns=phases.columns)
    # Natural frequency in rad/sample; report Hz-scale separately.
    omega = unwrapped.diff().mean().values.astype(float)
    plv = phase_locking_value(phases)
    K = zero_diagonal(plv.values.astype(float) * EEG_PLV_SCALE)
    delta = estimate_phase_delays(phases).values.astype(float)
    np.fill_diagonal(delta, 0.0)
    meta = {
        "omega_rad_per_sample": {ch: float(v) for ch, v in zip(EEG_CHANNELS, omega)},
        "omega_hz_approx": {
            ch: float(v * EEG_FS / (2.0 * np.pi)) for ch, v in zip(EEG_CHANNELS, omega)
        },
        "plv_matrix": plv.round(6).to_dict(),
        "mean_offdiag_plv": mean_offdiag(plv.values.astype(float)),
        "mean_offdiag_K": mean_offdiag(K),
        "mean_abs_offdiag_delta_rad": mean_offdiag(np.abs(delta)),
    }
    return omega, K, delta, meta


def simulate_eeg(
    omega: np.ndarray,
    K: np.ndarray,
    delta: np.ndarray,
    theta0: np.ndarray,
    n_samples: int,
) -> np.ndarray:
    t_eval = np.arange(n_samples, dtype=float)
    sol = solve_ivp(
        kuramoto_deriv,
        (0.0, float(n_samples - 1)),
        theta0.astype(float),
        t_eval=t_eval,
        args=(omega, K, delta),
        method=EEG_SOLVER,
        rtol=1e-6,
        atol=1e-8,
    )
    if not sol.success:
        print(f"    WARNING: EEG solve_ivp: {sol.message}")
    return sol.y  # (N, T)


def run_eeg_pipeline(summary: dict) -> pd.DataFrame:
    print("\n" + "=" * 72)
    print("EEG ALPHA-PHASE PIPELINE")
    print("=" * 72)
    print(f"  Sampling rate constant EEG_FS = {EEG_FS} Hz")
    print(f"  Detailed segment: subject {DETAILED_SUBJECT}, {DETAILED_STATE}, trial {DETAILED_TRIAL}")

    rows: list[dict] = []
    subjects_loaded: dict[str, pd.DataFrame] = {}

    for subj in EEG_SUBJECTS:
        subjects_loaded[subj] = load_eeg_subject(subj)
        print(f"  Loaded subject {subj}: {len(subjects_loaded[subj])} rows")

    # ----- Sweep all subject × state × trial -----
    print("\n  Sweep (subject × state × trial):")
    for subj in EEG_SUBJECTS:
        df = subjects_loaded[subj]
        for state in EEG_STATES:
            trials = sorted(df.loc[df["state"] == state, "trial"].unique())
            for trial in trials:
                seg = segment_eeg(df, state, int(trial))
                if seg is None or len(seg) < 50:
                    rows.append(
                        {
                            "subject": subj,
                            "state": state,
                            "trial": int(trial),
                            "n_samples": 0 if seg is None else int(len(seg)),
                            "status": "skipped_missing_or_short",
                        }
                    )
                    continue

                phases = phases_from_segment(seg)
                # Empirical median FS for this segment (diagnostic).
                ts = seg["timestamps"].values.astype(float)
                median_fs = float(1.0 / np.median(np.diff(ts))) if len(ts) > 1 else float("nan")

                omega, K, delta, meta = fit_eeg_params(phases)
                R_obs = order_parameter(phases.values.T)
                n_sim = min(EEG_SIM_SAMPLES, len(phases))
                n_cmp = min(EEG_COMPARE_SAMPLES, len(phases), n_sim)
                theta0 = phases.iloc[0].values.astype(float)
                theta_sim = simulate_eeg(omega, K, delta, theta0, n_sim)
                R_sim = order_parameter(theta_sim)
                cpe = circular_phase_error(phases.values.T[:, :n_cmp], theta_sim[:, :n_cmp])
                plv_sim = phase_locking_value(
                    pd.DataFrame(theta_sim[:, :n_cmp].T, columns=EEG_CHANNELS)
                )

                row = {
                    "subject": subj,
                    "state": state,
                    "trial": int(trial),
                    "n_samples": int(len(phases)),
                    "median_fs_hz": round(median_fs, 4),
                    "status": "ok",
                    "R_obs_mean": float(R_obs.mean()),
                    "R_obs_std": float(R_obs.std()),
                    "R_sim_mean": float(R_sim.mean()),
                    "R_sim_std": float(R_sim.std()),
                    "plv_obs_mean_offdiag": meta["mean_offdiag_plv"],
                    "plv_sim_mean_offdiag": mean_offdiag(plv_sim.values.astype(float)),
                    "circ_phase_err_rad": cpe["mean_abs_circ_error_rad"],
                    "circ_phase_err_deg": cpe["mean_abs_circ_error_deg"],
                    "omega_mean_rad_per_sample": float(np.mean(omega)),
                    "omega_mean_hz_approx": float(np.mean(list(meta["omega_hz_approx"].values()))),
                    "n_compare": int(n_cmp),
                }
                rows.append(row)
                print(
                    f"    {subj}/{state}/t{trial}: n={len(phases):5d}  "
                    f"R_obs={row['R_obs_mean']:.3f}  R_sim={row['R_sim_mean']:.3f}  "
                    f"PLV_obs={row['plv_obs_mean_offdiag']:.3f}  "
                    f"CPE={row['circ_phase_err_deg']:.1f}°"
                )

    metrics_df = pd.DataFrame(rows)
    metrics_path = OUTPUT_DIR / "eeg_segment_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\n  Wrote {metrics_path.name} ({len(metrics_df)} rows)")

    # ----- Detailed segment -----
    print("\n  Detailed segment analysis...")
    df_d = subjects_loaded[DETAILED_SUBJECT]
    seg_d = segment_eeg(df_d, DETAILED_STATE, DETAILED_TRIAL)
    if seg_d is None:
        raise RuntimeError(
            f"Detailed segment missing: subject {DETAILED_SUBJECT}, "
            f"{DETAILED_STATE}, trial {DETAILED_TRIAL}"
        )
    phases_d = phases_from_segment(seg_d)
    omega_d, K_d, delta_d, meta_d = fit_eeg_params(phases_d)
    n_sim = min(EEG_SIM_SAMPLES, len(phases_d))
    n_cmp = min(EEG_COMPARE_SAMPLES, len(phases_d), n_sim)
    theta0_d = phases_d.iloc[0].values.astype(float)
    theta_sim_d = simulate_eeg(omega_d, K_d, delta_d, theta0_d, n_sim)
    R_obs_d = order_parameter(phases_d.values.T[: , :n_cmp])
    R_sim_d = order_parameter(theta_sim_d[:, :n_cmp])
    cpe_d = circular_phase_error(phases_d.values.T[:, :n_cmp], theta_sim_d[:, :n_cmp])
    plv_obs_d = phase_locking_value(phases_d.iloc[:n_cmp])
    plv_sim_d = phase_locking_value(pd.DataFrame(theta_sim_d[:, :n_cmp].T, columns=EEG_CHANNELS))

    # Phase differences from TP9 (observed vs sim), first n_cmp samples.
    def pairwise_from_tp9(theta_NT: np.ndarray) -> dict[str, np.ndarray]:
        # theta_NT: (N, T)
        out = {}
        for j, ch in enumerate(EEG_CHANNELS):
            if ch == "TP9":
                continue
            out[ch] = wrap_to_pi(theta_NT[0] - theta_NT[j])
        return out

    obs_diff = pairwise_from_tp9(phases_d.values.T[:, :n_cmp])
    sim_diff = pairwise_from_tp9(theta_sim_d[:, :n_cmp])

    print(f"  Detailed n_samples={len(phases_d)}, compare={n_cmp}")
    print(f"  R_obs mean={R_obs_d.mean():.4f}, R_sim mean={R_sim_d.mean():.4f}")
    print(
        f"  CPE={cpe_d['mean_abs_circ_error_rad']:.4f} rad "
        f"({cpe_d['mean_abs_circ_error_deg']:.2f} deg)"
    )
    print(
        f"  PLV mean offdiag obs/sim: "
        f"{mean_offdiag(plv_obs_d.values.astype(float)):.4f} / "
        f"{mean_offdiag(plv_sim_d.values.astype(float)):.4f}"
    )

    ok = metrics_df[metrics_df["status"] == "ok"]
    summary["eeg"] = {
        "fs_hz_constant": EEG_FS,
        "channels": EEG_CHANNELS,
        "subjects": EEG_SUBJECTS,
        "states": EEG_STATES,
        "plv_to_K_scale": EEG_PLV_SCALE,
        "sim_samples": EEG_SIM_SAMPLES,
        "compare_samples": EEG_COMPARE_SAMPLES,
        "solver": EEG_SOLVER,
        "n_segments_ok": int((metrics_df["status"] == "ok").sum()),
        "n_segments_skipped": int((metrics_df["status"] != "ok").sum()),
        "sweep_R_obs_mean_overall": float(ok["R_obs_mean"].mean()) if len(ok) else None,
        "sweep_R_sim_mean_overall": float(ok["R_sim_mean"].mean()) if len(ok) else None,
        "sweep_plv_obs_mean_overall": float(ok["plv_obs_mean_offdiag"].mean()) if len(ok) else None,
        "sweep_circ_phase_err_deg_mean": float(ok["circ_phase_err_deg"].mean()) if len(ok) else None,
        "sweep_circ_phase_err_deg_median": float(ok["circ_phase_err_deg"].median()) if len(ok) else None,
        "detailed": {
            "subject": DETAILED_SUBJECT,
            "state": DETAILED_STATE,
            "trial": DETAILED_TRIAL,
            "n_samples": int(len(phases_d)),
            "n_compare": int(n_cmp),
            "fit": meta_d,
            "R_obs_mean": float(R_obs_d.mean()),
            "R_obs_std": float(R_obs_d.std()),
            "R_sim_mean": float(R_sim_d.mean()),
            "R_sim_std": float(R_sim_d.std()),
            "circular_phase_error": cpe_d,
            "plv_obs_mean_offdiag": mean_offdiag(plv_obs_d.values.astype(float)),
            "plv_sim_mean_offdiag": mean_offdiag(plv_sim_d.values.astype(float)),
        },
    }

    # --- Figures ---
    # Detailed sin(θ) waveforms: observed vs simulated (first n_cmp)
    t = np.arange(n_cmp)
    fig, axes = plt.subplots(len(EEG_CHANNELS), 1, figsize=(12, 2.0 * len(EEG_CHANNELS)), sharex=True)
    for i, (ax, ch) in enumerate(zip(axes, EEG_CHANNELS)):
        ax.plot(t, np.sin(phases_d.values[:n_cmp, i]), color="steelblue", lw=0.9, label="observed", alpha=0.9)
        ax.plot(t, np.sin(theta_sim_d[i, :n_cmp]), color="darkorange", lw=0.9, label="simulated", alpha=0.85)
        ax.set_ylabel(f"{ch}\nsin(θ)")
        ax.set_ylim(-1.35, 1.35)
        if i == 0:
            ax.set_title(
                f"EEG detailed segment — subject {DETAILED_SUBJECT}, "
                f"{DETAILED_STATE}, trial {DETAILED_TRIAL} (first {n_cmp} samples)"
            )
            ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("sample")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_eeg_detailed_waveforms.png")
    plt.close(fig)

    # Order parameter
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.plot(t, R_obs_d, label=r"$R(t)$ observed", lw=1.2)
    ax.plot(t, R_sim_d, label=r"$R(t)$ simulated", lw=1.2, alpha=0.9)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("sample")
    ax.set_ylabel(r"order parameter $R$")
    ax.set_title("EEG detailed segment: order parameter (sync statistic)")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_eeg_detailed_order_parameter.png")
    plt.close(fig)

    # Phase differences from TP9
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True)
    for ch, series in obs_diff.items():
        axes[0].plot(t, series, label=f"TP9−{ch}", lw=0.8)
    axes[0].set_ylabel("phase diff (rad)")
    axes[0].set_ylim(-np.pi, np.pi)
    axes[0].set_title("Observed phase differences from TP9")
    axes[0].legend(loc="upper right", fontsize=8)
    for ch, series in sim_diff.items():
        axes[1].plot(t, series, label=f"TP9−{ch}", lw=0.8)
    axes[1].set_ylabel("phase diff (rad)")
    axes[1].set_ylim(-np.pi, np.pi)
    axes[1].set_xlabel("sample")
    axes[1].set_title("Simulated phase differences from TP9 (constant-parameter Kuramoto)")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_eeg_detailed_phase_diff.png")
    plt.close(fig)

    # PLV heatmaps obs vs sim
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, mat, title in [
        (axes[0], plv_obs_d.values.astype(float), "PLV observed"),
        (axes[1], plv_sim_d.values.astype(float), "PLV simulated"),
    ]:
        im = ax.imshow(mat, cmap="magma", vmin=0, vmax=1)
        ax.set_xticks(range(len(EEG_CHANNELS)))
        ax.set_yticks(range(len(EEG_CHANNELS)))
        ax.set_xticklabels(EEG_CHANNELS)
        ax.set_yticklabels(EEG_CHANNELS)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("EEG detailed segment: phase-locking value matrices", y=1.02)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_eeg_detailed_plv.png", bbox_inches="tight")
    plt.close(fig)

    # Sweep heatmap: mean R_obs by subject × state (average over trials)
    if len(ok):
        pivot = ok.pivot_table(index="subject", columns="state", values="R_obs_mean", aggfunc="mean")
        # Stable column order
        pivot = pivot.reindex(columns=[c for c in EEG_STATES if c in pivot.columns])
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for ax, values_col, title, cmap in [
            (axes[0], "R_obs_mean", r"Mean observed $R$", "viridis"),
            (axes[1], "circ_phase_err_deg", "Mean circ. phase error (deg)", "magma"),
        ]:
            p = ok.pivot_table(index="subject", columns="state", values=values_col, aggfunc="mean")
            p = p.reindex(index=EEG_SUBJECTS, columns=EEG_STATES)
            im = ax.imshow(p.values.astype(float), aspect="auto", cmap=cmap)
            ax.set_xticks(range(len(EEG_STATES)))
            ax.set_xticklabels(EEG_STATES, rotation=20, ha="right")
            ax.set_yticks(range(len(EEG_SUBJECTS)))
            ax.set_yticklabels(EEG_SUBJECTS)
            ax.set_title(title)
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.suptitle("EEG sweep summary (mean over trials)", y=1.03)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "fig_eeg_sweep_summary.png", bbox_inches="tight")
        plt.close(fig)

    print(
        "  Saved: fig_eeg_detailed_waveforms.png, fig_eeg_detailed_order_parameter.png,"
    )
    print(
        "         fig_eeg_detailed_phase_diff.png, fig_eeg_detailed_plv.png, "
        "fig_eeg_sweep_summary.png"
    )
    return metrics_df


# =============================================================================
# Main
# =============================================================================
def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Kuramoto Oscillator Model")
    print(f"  Script dir : {SCRIPT_DIR}")
    print(f"  Data dir   : {DATA_DIR}")
    print(f"  Output dir : {OUTPUT_DIR}")

    summary: dict = {
        "project": "Kuramoto Oscillator Model",
        "author": "Samay Suratwala",
        "copyright": "Copyright (c) 2026 Samay Suratwala",
        "model": {
            "equation": "dθ_i/dt = ω_i - sum_j K_ij sin(θ_i - θ_j + δ_ij)",
            "notes": [
                "Constant-parameter modified Kuramoto estimated from data.",
                "Primary scientific interest: synchronization statistics (R, PLV), "
                "not pointwise trajectory forecasting.",
            ],
        },
        "constants": {
            "SMOOTH_WINDOW": SMOOTH_WINDOW,
            "PEAK_DISTANCE": PEAK_DISTANCE,
            "PROMINENCE_FACTOR": PROMINENCE_FACTOR,
            "COUPLING_SCALE": COUPLING_SCALE,
            "RATES_START_DATE": RATES_START_DATE,
            "RATES_SIM_DAYS": RATES_SIM_DAYS,
            "EEG_FS": EEG_FS,
            "EEG_PLV_SCALE": EEG_PLV_SCALE,
            "EEG_SIM_SAMPLES": EEG_SIM_SAMPLES,
            "EEG_COMPARE_SAMPLES": EEG_COMPARE_SAMPLES,
            "DETAILED_SUBJECT": DETAILED_SUBJECT,
            "DETAILED_STATE": DETAILED_STATE,
            "DETAILED_TRIAL": DETAILED_TRIAL,
            "MATURITY_LABELS": MATURITY_LABELS,
        },
    }

    run_treasury_pipeline(summary)
    metrics_df = run_eeg_pipeline(summary)

    out_json = OUTPUT_DIR / "results_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {out_json}")

    # ----- Console summary -----
    print("\n" + "=" * 72)
    print("RESULTS SUMMARY")
    print("=" * 72)
    t = summary["treasury"]
    print("Treasury")
    print(f"  Window          : {t['date_start']} → {t['date_end']} ({t['n_days_post_filter']} days)")
    print(f"  Phase samples   : {t['n_phase_samples_aligned']}")
    print(f"  R_obs mean±std  : {t['R_obs_mean']:.4f} ± {t['R_obs_std']:.4f}")
    print(f"  R_sim forward   : {t['R_sim_forward_mean']:.4f} ± {t['R_sim_forward_std']:.4f}")
    print(
        f"  Circ. phase err : {t['circular_phase_error']['mean_abs_circ_error_rad']:.4f} rad "
        f"({t['circular_phase_error']['mean_abs_circ_error_deg']:.2f} deg)  [hist re-sim vs obs]"
    )
    print(
        f"  PLV offdiag     : obs={t['plv_obs_mean_offdiag']:.4f}, "
        f"hist-sim={t['plv_hist_sim_mean_offdiag']:.4f}"
    )

    e = summary["eeg"]
    d = e["detailed"]
    print("EEG")
    print(f"  Segments OK     : {e['n_segments_ok']}  (skipped {e['n_segments_skipped']})")
    print(f"  Sweep mean R_obs: {e['sweep_R_obs_mean_overall']}")
    print(f"  Sweep mean R_sim: {e['sweep_R_sim_mean_overall']}")
    print(f"  Sweep mean PLV  : {e['sweep_plv_obs_mean_overall']}")
    print(f"  Sweep mean CPE° : {e['sweep_circ_phase_err_deg_mean']} (median {e['sweep_circ_phase_err_deg_median']})")
    print(
        f"  Detailed        : subject {d['subject']}, {d['state']}, trial {d['trial']} "
        f"(n={d['n_samples']}, compare={d['n_compare']})"
    )
    print(f"  Detailed R_obs  : {d['R_obs_mean']:.4f} ± {d['R_obs_std']:.4f}")
    print(f"  Detailed R_sim  : {d['R_sim_mean']:.4f} ± {d['R_sim_std']:.4f}")
    print(
        f"  Detailed CPE    : {d['circular_phase_error']['mean_abs_circ_error_rad']:.4f} rad "
        f"({d['circular_phase_error']['mean_abs_circ_error_deg']:.2f} deg)"
    )
    print(
        f"  Detailed PLV    : obs={d['plv_obs_mean_offdiag']:.4f}, "
        f"sim={d['plv_sim_mean_offdiag']:.4f}"
    )
    print("\nPrimary takeaway (to be confirmed in paper with these numbers):")
    print("  Constant-parameter modified Kuramoto is evaluated on synchronization")
    print("  statistics (R, PLV). Trajectory circular phase error quantifies")
    print("  model–data mismatch honestly; large CPE with comparable R/PLV means")
    print("  the model captures coupling structure more than pointwise paths.")
    print(f"\nAll artifacts in: {OUTPUT_DIR}")
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
