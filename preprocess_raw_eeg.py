"""Reproducible zero-phase Butterworth (8-12 Hz) + Hilbert analytic phase extraction from raw Muse EEG uV CSVs.

Source dataset: Jordan J. Bird et al. (2018), IEEE 9th Int. Conf. on Intelligent Systems
  https://github.com/jordan-bird/eeg-feature-generation/tree/master/dataset/original_data
Channels: TP9, AF7, AF8, TP10 (dry Muse headband electrodes, empirical sampling rate computed per file).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, sosfiltfilt, welch

ROOT = Path(__file__).resolve().parent
RAW_EEG_DIR = ROOT / "data" / "raw_eeg"
OUT_PHASE_CSV = ROOT / "data" / "eeg_hilbert_verified.csv"
OUT_SUMMARY_JSON = ROOT / "output" / "eeg_preprocessing_summary.json"
CHANNELS = ("TP9", "AF7", "AF8", "TP10")
SUBJECTS = ("a", "b", "c", "d")
STATES = ("concentrating", "neutral", "relaxed")


def extract_alpha_phase_hilbert(
    signal_uv: np.ndarray,
    fs_hz: float,
    low_hz: float = 8.0,
    high_hz: float = 12.0,
    order: int = 4,
    trim_sec: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Zero-phase SOS Butterworth bandpass + Hilbert analytic phase with edge-artifact trimming.

    Returns (phase_rad_trimmed, peak_alpha_freq_hz).
    """
    x = np.asarray(signal_uv, dtype=np.float64)
    # Remove DC offset and linearly interpolate any isolated NaNs before filtering
    idx = np.arange(len(x))
    ok = np.isfinite(x)
    if ok.sum() < max(64, int(3 * fs_hz)):
        raise ValueError("Insufficient finite EEG samples for bandpass filtering")
    if not ok.all():
        x = np.interp(idx, idx[ok], x[ok])
    x = x - np.mean(x)

    nyq = 0.5 * fs_hz
    sos = butter(order, [low_hz / nyq, high_hz / nyq], btype="bandpass", output="sos")
    filt = sosfiltfilt(sos, x)
    analytic = hilbert(filt)
    phase = np.angle(analytic)

    # Empirical peak frequency in 8-12 Hz band via Welch PSD on filtered interior
    trim_n = min(round(trim_sec * fs_hz), len(phase) // 6)
    interior = filt[trim_n : len(filt) - trim_n] if trim_n > 0 else filt
    freqs, psd = welch(interior, fs=fs_hz, nperseg=min(1024, len(interior)))
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    peak_hz = float(freqs[mask][int(np.argmax(psd[mask]))]) if mask.any() else float("nan")

    if trim_n > 0:
        phase = phase[trim_n : len(phase) - trim_n]
    return phase, peak_hz


def run_preprocessing() -> dict:
    frames = []
    meta_rows = []
    for subj in SUBJECTS:
        for state in STATES:
            for trial in (1, 2):
                fp = RAW_EEG_DIR / f"subject{subj}-{state}-{trial}.csv"
                if not fp.exists():
                    continue
                df = pd.read_csv(fp)
                if not all(c in df.columns for c in ("timestamps", *CHANNELS)):
                    continue
                df = df.sort_values("timestamps").reset_index(drop=True)
                dt = np.diff(df["timestamps"].to_numpy(dtype=np.float64))
                pos_dt = dt[dt > 0]
                if len(pos_dt) < 500:
                    continue
                fs_est = float(1.0 / np.median(pos_dt))
                # Reject files with extreme sampling rate glitches or too short for 50/50 split + 1s trim
                if not (150.0 <= fs_est <= 350.0) or len(df) < int(6.0 * fs_est):
                    continue
                # Extract each channel with uniform trim window computed from fs_est
                trim_n = min(round(1.0 * fs_est), len(df) // 6)
                ch_phases = {}
                peak_freqs = []
                for ch in CHANNELS:
                    ph, pk = extract_alpha_phase_hilbert(
                        df[ch].to_numpy(dtype=np.float64), fs_hz=fs_est, trim_sec=1.0
                    )
                    ch_phases[f"{ch}_phase"] = ph
                    peak_freqs.append(pk)
                ts_trim = df["timestamps"].to_numpy(dtype=np.float64)[trim_n : len(df) - trim_n]
                seg = pd.DataFrame(
                    {
                        "subject": subj,
                        "state": state,
                        "trial": trial,
                        "timestamps": ts_trim,
                        **ch_phases,
                    }
                )
                frames.append(seg)
                meta_rows.append(
                    {
                        "file": fp.name,
                        "subject": subj,
                        "state": state,
                        "trial": trial,
                        "raw_samples": len(df),
                        "trimmed_samples": len(seg),
                        "empirical_fs_hz": round(fs_est, 2),
                        "mean_alpha_peak_hz": round(float(np.nanmean(peak_freqs)), 3),
                        "dropout_pct": round(float(np.mean(dt > 3.0 * np.median(pos_dt)) * 100.0), 3),
                    }
                )

    if not frames:
        raise RuntimeError("No valid raw EEG CSV files processed")
    full = pd.concat(frames, ignore_index=True)
    OUT_PHASE_CSV.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(OUT_PHASE_CSV, index=False)

    # Cross-check empirical mean R_obs vs legacy pre-extracted course CSVs (if present)
    legacy_r = []
    hilb_r = []
    for subj in SUBJECTS:
        leg_p = ROOT / "data" / f"subject{subj}_alpha_phase.csv"
        if not leg_p.exists():
            continue
        leg = pd.read_csv(leg_p)
        pcols = [f"{ch}_phase" for ch in CHANNELS]
        for (st, tr), g_l in leg.groupby(["state", "trial"]):
            g_h = full[(full["subject"] == subj) & (full["state"] == st) & (full["trial"] == tr)]
            if len(g_h) > 100 and len(g_l) > 100:
                legacy_r.append(float(np.abs(np.mean(np.exp(1j * g_l[pcols].to_numpy()), axis=1)).mean()))
                hilb_r.append(float(np.abs(np.mean(np.exp(1j * g_h[pcols].to_numpy()), axis=1)).mean()))

    summary = {
        "source": "Jordan J. Bird et al. (2018) IEEE 9th Int. Conf. on Intelligent Systems — raw Muse uV",
        "filter": "4th-order zero-phase SOS Butterworth bandpass 8-12 Hz + Hilbert analytic angle + 1.0s edge trim",
        "n_raw_segments_processed": len(meta_rows),
        "total_trimmed_samples": len(full),
        "mean_empirical_fs_hz": round(float(np.mean([m["empirical_fs_hz"] for m in meta_rows])), 2),
        "mean_alpha_peak_hz": round(float(np.mean([m["mean_alpha_peak_hz"] for m in meta_rows])), 3),
        "legacy_vs_hilbert_R_obs": {
            "n_matched_segments": len(legacy_r),
            "legacy_mean_R": round(float(np.mean(legacy_r)), 4) if legacy_r else None,
            "hilbert_verified_mean_R": round(float(np.mean(hilb_r)), 4) if hilb_r else None,
            "pearson_corr_R": round(float(np.corrcoef(legacy_r, hilb_r)[0, 1]), 4) if len(legacy_r) >= 3 else None,
        },
        "segments": meta_rows,
    }
    OUT_SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = run_preprocessing()
    print(f"Processed {s['n_raw_segments_processed']} raw EEG trials | {s['total_trimmed_samples']} trimmed samples | mean fs={s['mean_empirical_fs_hz']} Hz | alpha peak={s['mean_alpha_peak_hz']} Hz")
    print("Legacy vs Hilbert-Verified R_obs:", s["legacy_vs_hilbert_R_obs"])
