import hashlib
import pandas as pd
import pytest
from src.dataset import local_paths,read_protocol
from scripts.extract_dataset_features import extract_rows
from scripts.check_dataset import audit_dataset
from scripts.check_audio_sample import check_audio
from src.feature_extraction import feature_names


def test_local_audit_and_sample(local_dataset):
    result=audit_dataset(local_dataset,True)
    assert result["valid"] and all(p["audio_files"]==8 for p in result["partitions"].values())
    p=result["partitions"]["train"]
    assert p["class_counts"]=={"bonafide":4,"spoof":4}
    assert p["sample_rate_counts"]=={16000:8}
    assert check_audio(p["representative_audio"])["channels"]==1


def test_smoke_exact_four_success_and_overwrite(local_dataset,tmp_path,run_cli,capsys):
    output=tmp_path/"smoke.csv"
    args=["--dataset-root",local_dataset,"--partition","train","--per-class",2,"--output",output]
    run_cli("scripts.extract_dataset_features",*args)
    frame=pd.read_csv(output)
    assert len(frame)==4 and frame.label.value_counts().to_dict()=={0:2,1:2}
    assert [c for c in frame if c in feature_names()]==feature_names()
    assert "bonafide=2, spoof=2; failed=0" in capsys.readouterr().out
    before=output.read_bytes()
    with pytest.raises(FileExistsError): run_cli("scripts.extract_dataset_features",*args)
    assert output.read_bytes()==before


def test_attack_filter_is_deterministic(local_dataset):
    protocol,audio,split=local_paths(local_dataset,"train")
    a=read_protocol(protocol,audio,split,2,42,["A02"])
    b=read_protocol(protocol,audio,split,2,42,["A02"])
    pd.testing.assert_frame_equal(a,b)
    assert set(a.loc[a.label==1,"system_id"])=={"A02"}


def test_failed_audio_never_writes_partial_output(local_dataset,tmp_path,run_cli):
    _,audio,_=local_paths(local_dataset,"train")
    for path in audio.glob("*.flac"): path.write_bytes(b"bad")
    output=tmp_path/"failed.csv"
    with pytest.raises(ValueError,match="no CSV"):
        run_cli("scripts.extract_dataset_features","--dataset-root",local_dataset,"--per-class",2,"--output",output)
    assert not output.exists()


def test_malformed_and_missing_protocol_audio(local_dataset):
    protocol,audio,_=local_paths(local_dataset,"train")
    protocol.write_text(protocol.read_text()+"\nbad row\n")
    next(audio.glob("*.flac")).unlink()
    result=audit_dataset(local_dataset)
    assert not result["valid"] and result["partitions"]["train"]["malformed_rows"]==1
    assert result["partitions"]["train"]["missing_protocol_audio"]==1
