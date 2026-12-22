from __future__ import annotations
import io
from math import gcd
import numpy as np
from scipy.signal import resample_poly
from .validation import finite_array, integer, scalar


def decode_audio(data):
    """Decode WAV/FLAC only, retaining native-rate metadata and returning fresh mono samples."""
    if not isinstance(data, (bytes, bytearray, memoryview)) or not len(data):
        raise ValueError("Audio data must contain non-empty WAV or FLAC bytes")
    import soundfile as sf
    try:
        with sf.SoundFile(io.BytesIO(bytes(data))) as handle:
            if handle.format not in {"WAV", "WAVEX", "RF64", "FLAC"}:
                raise ValueError("Unsupported audio format; use WAV or FLAC")
            metadata = {"sample_rate": int(handle.samplerate), "channels": int(handle.channels),
                        "frames": int(handle.frames), "duration": float(handle.frames / handle.samplerate),
                        "format": handle.format, "size_bytes": len(data)}
            signal = handle.read(dtype="float64", always_2d=True)
    except (RuntimeError, TypeError, OSError) as exc:
        raise ValueError("Malformed or unsupported WAV/FLAC audio") from exc
    finite_array(signal, 2, "Decoded audio")
    mono = signal.mean(axis=1)
    finite_array(mono, 1, "Mono audio")
    return mono, metadata


def load_audio_bytes(data: bytes) -> tuple[np.ndarray, int]:
    mono, metadata = decode_audio(data)
    return mono, metadata["sample_rate"]


def load_wav_bytes(data: bytes) -> tuple[np.ndarray, int]:
    return load_audio_bytes(data)


def resample_linear(signal, old_sr: int, new_sr: int = 16000):
    """Compatibility name for deterministic anti-aliased polyphase resampling."""
    x = finite_array(signal, 1, "Signal")
    old_sr, new_sr = integer(old_sr, "Source sample rate"), integer(new_sr, "Target sample rate")
    if old_sr == new_sr:
        return x.copy()
    divisor = gcd(old_sr, new_sr)
    result = resample_poly(x, new_sr // divisor, old_sr // divisor)
    return finite_array(result, 1, "Resampled signal").copy()


def frame_signal(signal, sample_rate, frame_ms=25.0, hop_ms=10.0):
    x = finite_array(signal, 1, "Signal")
    sample_rate = integer(sample_rate, "Sample rate")
    length = int(round(sample_rate * scalar(frame_ms, "Frame duration", 0, strict_min=True) / 1000))
    hop = int(round(sample_rate * scalar(hop_ms, "Hop duration", 0, strict_min=True) / 1000))
    if length < 1 or hop < 1:
        raise ValueError("Frame and hop must contain at least one sample")
    if x.size < length:
        x = np.pad(x, (0, length - x.size))
    return np.lib.stride_tricks.sliding_window_view(x, length)[::hop].copy()


def apply_hamming_window(frames):
    a = finite_array(frames, 2, "Frames")
    return a * np.hamming(a.shape[1])[None, :]


def select_active_frames(frames, rel_thresh_db=-40.0, abs_thresh=1e-5):
    a = finite_array(frames, 2, "Frames")
    relative = scalar(rel_thresh_db, "Relative activity threshold", maximum=0)
    absolute = scalar(abs_thresh, "Absolute activity threshold", minimum=0)
    rms = np.sqrt(np.mean(a * a, axis=1))
    if not np.isfinite(rms).all():
        raise ValueError("Frame energy is not finite")
    threshold = max(absolute, float(rms.max() * 10 ** (relative / 20)))
    mask = rms >= threshold
    if not mask.any():
        mask[int(np.argmax(rms))] = True
    return a[mask].copy(), mask.copy()
