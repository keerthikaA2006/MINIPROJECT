import io
import wave
import numpy as np
from src.preprocessing import frame_signal, apply_hamming_window, select_active_frames, load_wav_bytes
from src.wiener_hopf import autocorrelation_biased, build_wiener_hopf_system, solve_wiener_hopf, compute_prediction_residual
from src.feature_extraction import extract_recording_features, feature_names


def tone():
    return .2 * np.sin(2 * np.pi * 440 * np.arange(32000) / 16000)


def test_frame_shape():
    assert frame_signal(tone(), 16000).shape[1] == 400


def test_short_signal_is_padded():
    assert frame_signal(np.ones(20), 16000).shape == (1, 400)


def test_window_does_not_mutate_input():
    original = np.ones((2, 10))
    result = apply_hamming_window(original)
    assert np.all(original == 1) and not np.all(result == 1)


def test_active_selection_always_retains_one():
    assert select_active_frames(np.zeros((2, 10)))[1].sum() == 1


def test_wiener_hopf_pipeline():
    frame = tone()[:400]
    R, r = build_wiener_hopf_system(frame)
    coefficients = solve_wiener_hopf(R, r)
    assert R.shape == (12, 12)
    assert coefficients.shape == (12,)
    assert compute_prediction_residual(frame, coefficients).size == 388


def test_biased_autocorrelation():
    assert autocorrelation_biased(np.array([1., 2., 3.]), 1)[0] == 14 / 3


def test_extracts_exactly_39_features():
    result = extract_recording_features(tone(), 16000)
    assert len(result["features"]) == 39
    assert list(result["features"]) == feature_names()


def test_wav_loader():
    buffer = io.BytesIO()
    wav = wave.open(buffer, "wb")
    wav.setparams((1, 2, 16000, 10, "NONE", ""))
    wav.writeframes(np.zeros(10, dtype="<i2").tobytes())
    wav.close()
    signal, sample_rate = load_wav_bytes(buffer.getvalue())
    assert sample_rate == 16000 and signal.shape == (10,)
