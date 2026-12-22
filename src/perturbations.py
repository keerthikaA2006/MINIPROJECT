"""Deterministic waveform perturbations and identity-based augmentation seeds."""
import hashlib
import numpy as np
from .validation import finite_array, integer, scalar

PERTURBATION_VERSION = 1
PERTURBATION_NAMES = ("noise_30db", "noise_20db", "gain_90pct", "shift_10ms")


def recording_seed(identifier, seed=42):
    integer(seed, "Seed", 0)
    digest = hashlib.sha256((str(seed) + ":" + str(identifier)).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def add_noise(signal, snr_db, seed=42):
    x = finite_array(signal, 1, "Signal")
    snr_db = scalar(snr_db, "SNR")
    seed = integer(seed, "Seed", 0)
    power = float(np.mean(x * x))
    if not np.isfinite(power) or power <= 1e-24:
        raise ValueError("Cannot define noise SNR for silent or invalid-power audio")
    try:
        ratio = 10.0 ** (snr_db / 10)
    except OverflowError as exc:
        raise ValueError("SNR is outside the supported numeric range") from exc
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("SNR is outside the supported numeric range")
    noise = np.random.default_rng(seed).normal(size=x.size)
    result = x + noise * np.sqrt(power / (ratio * np.mean(noise * noise)))
    return finite_array(result, 1, "Noisy signal")


def perturbations(signal, sample_rate):
    x = finite_array(signal, 1, "Signal")
    sample_rate = integer(sample_rate, "Sample rate")
    shift = min(x.size, max(1, int(round(sample_rate * .01))))
    shifted = np.zeros_like(x)
    shifted[shift:] = x[:-shift]
    # A silent recording has no defined SNR: do not claim an exact-SNR augmentation.
    silent = np.mean(x*x) <= 1e-24
    return {"noise_30db": x.copy() if silent else add_noise(x, 30),
            "noise_20db": x.copy() if silent else add_noise(x, 20),
            "gain_90pct": .9 * x, "shift_10ms": shifted}
