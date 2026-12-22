from __future__ import annotations
import numpy as np
from .preprocessing import frame_signal, select_active_frames, apply_hamming_window, resample_linear
from .wiener_hopf import build_wiener_hopf_system, solve_wiener_hopf, compute_prediction_residual

FEATURE_VERSION = 2

from .validation import finite_array, integer

STATS = ("prediction_gain", "residual_energy", "residual_abs_mean", "residual_std",
         "residual_skewness", "residual_kurtosis", "residual_zero_crossing_rate")


def feature_names(order=12):
    order = integer(order, "Predictor order")
    names = []
    for i in range(1, order + 1):
        names.extend((f"lpc_{i}_mean", f"lpc_{i}_std"))
    for name in STATS:
        names.extend((f"{name}_mean", f"{name}_std"))
    return names + ["active_frame_ratio"]


def analyze_frame(frame, order=12, reg_lambda=1e-6):
    x = finite_array(frame, 1, "Frame").copy()
    x -= x.mean()
    x = apply_hamming_window(x[None, :])[0]
    R, r = build_wiener_hopf_system(x, order, reg_lambda)
    coeffs = solve_wiener_hopf(R, r)
    residuals = compute_prediction_residual(x, coeffs)
    input_energy = float(np.mean(x[order:] ** 2))
    residual_energy = float(np.mean(residuals ** 2))
    prediction_gain = float(10 * np.log10((input_energy + 1e-12) / (residual_energy + 1e-12)))
    std = float(np.std(residuals))
    normalized = (residuals - residuals.mean()) / std if std > 1e-12 else np.zeros_like(residuals)
    zcr = float(np.mean(residuals[:-1] * residuals[1:] < 0)) if residuals.size > 1 else 0.0
    return {"coeffs": coeffs, "residuals": residuals, "input_energy": input_energy, "prediction_gain": prediction_gain,
            "residual_energy": residual_energy, "residual_abs_mean": float(np.mean(abs(residuals))),
            "residual_std": std, "residual_skewness": float(np.mean(normalized ** 3)),
            "residual_kurtosis": float(np.mean(normalized ** 4) - 3),
            "residual_zero_crossing_rate": zcr}


def extract_recording_features(signal, sample_rate, frame_ms=25, hop_ms=10, order=12,
                               reg_lambda=1e-6, rel_thresh_db=-40, abs_thresh=1e-5):
    x = resample_linear(signal, sample_rate, 16000)
    frames = frame_signal(x, 16000, frame_ms, hop_ms)
    active, mask = select_active_frames(frames, rel_thresh_db, abs_thresh)
    rows = [analyze_frame(frame, order, reg_lambda) for frame in active]
    result = {}
    coeffs = np.stack([row["coeffs"] for row in rows])
    for i in range(order):
        result[f"lpc_{i+1}_mean"] = float(coeffs[:, i].mean())
        result[f"lpc_{i+1}_std"] = float(coeffs[:, i].std())
    for name in STATS:
        values = np.array([row[name] for row in rows])
        result[f"{name}_mean"] = float(values.mean())
        result[f"{name}_std"] = float(values.std())
    result["active_frame_ratio"] = float(mask.mean())
    if list(result) != feature_names(order) or not np.isfinite(list(result.values())).all():
        raise ValueError("Feature extraction produced an invalid result")
    arrays = {name: np.array([row[name] for row in rows]) for name in (*STATS, "input_energy", "coeffs", "residuals")}
    times = (np.flatnonzero(mask) * round(16000 * hop_ms / 1000) + frames.shape[1] / 2) / 16000
    return {"features": result, "per_frame": rows, "per_frame_arrays": arrays,
            "activity_mask": mask, "active_frame_times": times}
