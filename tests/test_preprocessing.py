import io
import numpy as np
import pytest
import soundfile as sf
from src.preprocessing import load_audio_bytes, decode_audio, frame_signal, apply_hamming_window, select_active_frames, resample_linear


@pytest.mark.parametrize("format", ["WAV", "FLAC"])
@pytest.mark.parametrize("channels", [1, 2, 3])
def test_decode_formats_channels_and_bytes_immutability(format, channels):
    x = np.column_stack([np.linspace(-.3, .3, 40) + .01*i for i in range(channels)])
    output = io.BytesIO()
    sf.write(output, x, 16000, format=format, subtype="PCM_16")
    raw = output.getvalue()
    before = bytes(raw)
    decoded, metadata = decode_audio(raw)
    assert metadata["channels"] == channels and metadata["sample_rate"] == 16000
    assert decoded.dtype == np.float64 and raw == before
    np.testing.assert_allclose(decoded, x.mean(axis=1), atol=4e-5)


@pytest.mark.parametrize("raw", [b"", b"invalid audio", None, [1, 2]])
def test_invalid_bytes_rejected(raw):
    with pytest.raises(ValueError):
        load_audio_bytes(raw)


def test_unsupported_decodable_format_rejected():
    output = io.BytesIO()
    sf.write(output, np.ones(20)*.1, 16000, format="AIFF")
    with pytest.raises(ValueError, match="Unsupported"):
        load_audio_bytes(output.getvalue())


def test_nonfinite_wav_rejected():
    output = io.BytesIO()
    sf.write(output, np.array([0., np.nan, np.inf]), 16000, format="WAV", subtype="FLOAT")
    with pytest.raises(ValueError):
        load_audio_bytes(output.getvalue())


@pytest.mark.parametrize("signal,rate,frame,hop", [([],16000,25,10), ([[1]],16000,25,10), ([np.nan],16000,25,10), ([1],0,25,10), ([1],True,25,10), ([1],16000,0,10), ([1],16000,25,0), ([1],16000,np.inf,10), ([1],16000,25,np.nan)])
def test_framing_invalid_parameters(signal, rate, frame, hop):
    with pytest.raises(ValueError):
        frame_signal(signal, rate, frame, hop)


def test_framing_excludes_tail_and_preserves_input():
    x = np.arange(750.)
    original = x.copy()
    frames = frame_signal(x, 16000)
    assert frames.shape == (3, 400)
    np.testing.assert_array_equal(frames[-1], x[320:720])
    frames[0, 0] = -1
    np.testing.assert_array_equal(x, original)


def test_window_values_and_new_array():
    x = np.ones((2, 8))
    result = apply_hamming_window(x)
    np.testing.assert_allclose(result[0], np.hamming(8))
    assert not np.shares_memory(x, result)
    np.testing.assert_array_equal(x, np.ones((2, 8)))


@pytest.mark.parametrize("frames,relative,absolute", [([[]],-40,1e-5), ([[np.inf]],-40,1e-5), ([[1]],1,1e-5), ([[1]],-40,-1), ([[1]],np.nan,1e-5)])
def test_activity_invalid(frames, relative, absolute):
    with pytest.raises(ValueError):
        select_active_frames(frames, relative, absolute)


def test_activity_threshold_and_fallback():
    frames = np.array([[0,0], [.001,.001], [1.,1.]])
    selected, mask = select_active_frames(frames, -40, .01)
    assert mask.tolist() == [False, False, True]
    selected[0,0] = 9
    assert frames[2,0] == 1
    assert select_active_frames(frames, -40, 2)[1].tolist() == [False, False, True]


@pytest.mark.parametrize("rate", [0, -1, 1.5, True])
def test_invalid_resampling_rates(rate):
    with pytest.raises(ValueError):
        resample_linear(np.ones(10), rate)
