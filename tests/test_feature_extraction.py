import numpy as np
import pytest
from src.feature_extraction import *


def test_feature_order_types_per_frame_and_immutability():
    x = np.random.default_rng(42).normal(0,.1,2500)
    before = x.copy()
    result = extract_recording_features(x,16000)
    assert list(result["features"]) == feature_names() and len(result["features"]) == 39
    assert all(type(v) is float and np.isfinite(v) for v in result["features"].values())
    assert result["per_frame_arrays"]["coeffs"].shape[1] == 12
    assert len(result["active_frame_times"]) == int(result["activity_mask"].sum())
    assert np.all(np.diff(result["active_frame_times"]) > 0)
    np.testing.assert_array_equal(x,before)


def test_zero_residual_definitions():
    result = analyze_frame(np.zeros(400))
    assert result["input_energy"] == result["residual_energy"] == result["prediction_gain"] == 0
    assert result["residual_skewness"] == 0 and result["residual_kurtosis"] == -3
    assert result["residual_zero_crossing_rate"] == 0
    np.testing.assert_array_equal(result["residuals"],np.zeros(388))


@pytest.mark.parametrize("frame", [[], [[1,2]], [np.nan]*400, [1]*12])
def test_bad_frames_rejected(frame):
    with pytest.raises(ValueError):
        analyze_frame(frame)
