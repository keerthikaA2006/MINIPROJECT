import numpy as np
import pandas as pd
import pytest
from src.dataset import local_paths,read_protocol
from scripts.extract_dataset_features import extract_rows
from scripts.generate_noise_features import generate_noise_features
from src.perturbations import add_noise,recording_seed
from src.feature_extraction import feature_names


def test_noise_exact_snr_and_input_preserved():
    x=np.sin(np.arange(1000)*.3)*.1
    before=x.copy()
    noisy=add_noise(x,20,recording_seed("example"))
    assert 10*np.log10(np.mean(x*x)/np.mean((noisy-x)**2))==pytest.approx(20)
    np.testing.assert_array_equal(x,before)
    assert recording_seed("a")==recording_seed("a") and recording_seed("a")!=recording_seed("b")


@pytest.mark.parametrize("x,snr", [([],20),([0,0],20),([np.nan,1],20),([1,2],np.nan),([1,2],10000)])
def test_invalid_augmentation(x,snr):
    with pytest.raises(ValueError): add_noise(x,snr)


def test_pair_identity_order_independence_and_no_raw_changes(local_dataset):
    protocol,audio,split=local_paths(local_dataset,"dev")
    clean=extract_rows(read_protocol(protocol,audio,split,2))
    before=clean.copy(deep=True)
    original={p:p.read_bytes() for p in audio.glob("*.flac")}
    a=generate_noise_features(clean).sort_values("audio_file_name").reset_index(drop=True)
    b=generate_noise_features(clean.iloc[::-1]).sort_values("audio_file_name").reset_index(drop=True)
    pd.testing.assert_frame_equal(a,b)
    pd.testing.assert_frame_equal(clean,before)
    assert set(a.audio_file_name)==set(clean.audio_file_name)
    assert (a.noise_snr_db==20).all()
    assert all(p.read_bytes()==raw for p,raw in original.items())
