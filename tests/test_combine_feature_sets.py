import pandas as pd
import pytest
from src.feature_extraction import feature_names
from scripts.combine_feature_sets import combine_feature_sets


def test_combination_preserves_pairs_and_schema(numeric_tables):
    clean=numeric_tables["validation"]
    noisy=clean.iloc[:4].copy()
    noisy["variant"],noisy["noise_snr_db"]="20db",20.
    result=combine_feature_sets([clean,noisy])
    assert len(result)==24 and list(result.columns[-39:])==feature_names()
    assert len(clean)==20


@pytest.mark.parametrize("problem", ["duplicate","label","speaker","split","order"])
def test_conflicting_combinations_rejected(numeric_tables,problem):
    clean=numeric_tables["validation"]
    noisy=clean.iloc[:4].copy()
    noisy["variant"]="20db"
    if problem=="duplicate": noisy["variant"]="clean"
    if problem=="label": noisy["label"]=1-noisy.label
    if problem=="speaker": noisy["speaker_id"]="different"
    if problem=="split": noisy["split"]="train"
    if problem=="order": noisy=noisy[noisy.columns[::-1]]
    with pytest.raises(ValueError): combine_feature_sets([clean,noisy])
