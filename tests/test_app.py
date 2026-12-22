"""Presentation contracts; synthetic fixtures are never production recordings."""
import copy
import io
from pathlib import Path
from unittest.mock import Mock
import joblib
import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import matplotlib
matplotlib.use("Agg")  # Non-interactive rendering; no GUI state across Streamlit threads.
import matplotlib.pyplot as plt
import ui_presentation as ui
from src import inference
from src.preprocessing import decode_audio

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def display_case(reliable_bundle):
    raw = io.BytesIO()
    sf.write(raw, .2 * np.sin(np.arange(16000) * .12), 16000, format="WAV")
    data = raw.getvalue()
    x, metadata = decode_audio(data)
    result = inference.predict_recording_with_reliability(x, 16000, reliable_bundle)
    segments = inference.score_segments(x, 16000, reliable_bundle)
    return data, metadata, result, segments, reliable_bundle


@pytest.mark.parametrize('decision,state', list(ui.DECISION_STATES.items()))
def test_decision_visual_mapping(decision, state):
    assert ui.DECISION_STATES[decision] == state
    source = (ROOT / 'app.py').read_text(encoding='utf-8')
    assert '.st-key-result-' + state in source
    assert {'bonafide':'#16804a', 'spoof':'#dc4444', 'uncertain':'#d28b16'}[state] in source


def test_formatting_and_metadata(display_case):
    raw, metadata, r, _, _ = display_case
    table = ui.metadata_table('C:/private/recording.wav',len(raw),metadata).set_index('Recording information').Value
    assert table['Filename'] == 'recording.wav'
    assert table['File size'] == f'{len(raw)/1024:.2f} KB'
    assert table['Duration'] == '1.00 seconds'
    assert table['Original sample rate'] == table['Analysis sample rate'] == '16000 Hz'
    assert table['Channels'] == '1'
    assert ui.percentage(.43894399316248506) == '43.89%'


@pytest.mark.parametrize('failed',range(4))
def test_each_reliability_status_and_reason_order(display_case,failed):
    _,_,r,_,_=display_case
    for i,key in enumerate(ui.STATUS_KEYS):
        r[key] = i != failed
    table=ui.reliability_table(r)
    assert list(table.Status) == ['✗ Failed' if i==failed else '✓ Passed' for i in range(4)]
    assert table.iloc[0].Measurement == f"{r['global_distance']:.3f}"
    assert table.iloc[1].Measurement == ui.percentage(r['maximum_probability_variation'])
    reasons=list(inference.UNCERTAINTY_EXPLANATIONS)
    r['uncertainty_reasons']=reasons
    assert ui.reason_messages(r) == [
        'The recording is outside the calibrated training feature distribution.',
        'The classifier changed excessively under controlled perturbation.',
        'The recording is outside the calibrated feature distribution of the predicted class.',
        'The closest class-specific feature reference disagrees with the classifier.']
    assert ui.status_lines(r)[failed] == ui.STATUS_MESSAGES[failed][1]


def test_perturbations_and_class_limits(display_case):
    _,_,r,_,b=display_case
    r['spoof_probability']=.1
    r['perturbation_probabilities']={'noise_30db':.5389,'noise_20db':.7,'gain_90pct':.1,'shift_10ms':.2}
    r['stability_threshold']=.52
    table=ui.perturbation_table(r)
    assert list(table.Perturbation)==['30 dB noise','20 dB noise','90% gain','10 ms shift']
    assert table.iloc[0]['Absolute change']=='43.89 pp'
    assert list(table.Interpretation)==['Within limit','Exceeds limit','Within limit','Within limit']
    classes=ui.class_table(r,b)
    assert list(classes['Class reference'])==['Bonafide','Spoof']
    assert classes.iloc[0].Limit==f"{b['reliability']['class_domain_thresholds']['bonafide']:.3f}"


def test_lpc_and_signed_ranking(display_case):
    _,_,r,_,_=display_case
    assert list(ui.lpc_table(r['features'])['LPC coefficient'])==[f'LPC {i}' for i in range(1,13)]
    original=copy.deepcopy(r['explanation'])
    top=ui.top_contributions(original)
    assert len(top)==12
    assert [abs(v) for _,v in top]==sorted([abs(v) for v in original['contributions'].values()],reverse=True)[:12]
    assert all(original['contributions'][name]==value for name,value in top)
    assert len(original['contributions'])==39
    assert original==r['explanation']


def test_exports_exact_values_and_no_mutation(display_case):
    raw,meta,r,segments,b=display_case
    before=joblib.hash((r,segments,b,meta))
    csv,txt=ui.analysis_exports('C:/private/example.wav',raw,meta,r,segments,b)
    rows=pd.read_csv(io.BytesIO(csv),keep_default_na=False)
    vals=rows[rows.Section=='Inference'].set_index('Field').Value
    for key in ('spoof_probability','bonafide_probability','decision_threshold','global_distance','global_distance_threshold','stability_threshold','maximum_probability_variation','predicted_class_distance','predicted_class_distance_threshold'):
        assert float(vals[key])==r[key]
    assert vals['final_decision']==r['final_decision']
    assert len(rows[rows.Section=='Exact contributions'])==39
    assert len(rows[rows.Section=='Top contributions'])==12
    assert 'Recording: example.wav' in txt.decode()
    assert b'C:/private' not in csv+txt
    assert joblib.hash((r,segments,b,meta))==before
    assert rows[(rows.Section=='Recording')&(rows.Field=='Filename')].Value.iloc[0]=='example.wav'


@pytest.mark.parametrize('samples',[80,16000,53872])
def test_segments_chronology_and_tail(reliable_bundle,samples):
    signal=np.sin(np.arange(samples)*.1)*.1
    rows=inference.score_segments(signal,16000,reliable_bundle)
    starts=[row['start_seconds'] for row in rows]
    assert starts==sorted(set(starts))
    assert rows[0]['start_seconds']==0
    assert rows[-1]['end_seconds']==samples/16000
    assert all(row['start_seconds']<row['end_seconds'] and row['end_seconds']<=samples/16000 for row in rows)
    assert all(rows[i]['start_seconds']<=rows[i-1]['end_seconds'] for i in range(1,len(rows)))
    assert list(ui.segment_table(rows,.5)['Start (s)'])==[f'{x:.3f}' for x in starts]


def app_source(model_path,raw=None):
    source=(ROOT/'app.py').read_text(encoding='utf-8')
    source=source.replace('pathlib.Path(__file__).resolve().parent / "models/reliability_model_v2.joblib"','pathlib.Path('+repr(str(model_path))+')')
    if raw is not None:
        source=source.replace('upload = st.file_uploader("Upload WAV or FLAC audio", type=["wav", "flac"])','import io\nupload = io.BytesIO('+repr(raw)+')')
    return source


@pytest.mark.parametrize('decision',list(ui.DECISION_STATES))
def test_render_all_decisions_once_without_mutation(display_case,tmp_path,monkeypatch,decision):
    from streamlit.testing.v1 import AppTest
    raw,meta,r,segments,b=display_case
    r['final_decision']=decision
    r['uncertainty_reasons']=list(inference.UNCERTAINTY_EXPLANATIONS) if decision=='Uncertain' else []
    for key in ui.STATUS_KEYS:
        r[key]=decision!='Uncertain'
    path=tmp_path/'model.joblib'; joblib.dump(b,path)
    before=joblib.hash((r,segments,b)); model_bytes=path.read_bytes()
    predict=Mock(return_value=r); segment=Mock(return_value=segments)
    monkeypatch.setattr(inference,'predict_recording_with_reliability',predict)
    monkeypatch.setattr(inference,'score_segments',segment)
    original_figures=plt.get_fignums()
    app=AppTest.from_string(app_source(path,raw)).run(timeout=45)
    assert not app.exception and not app.error
    assert [x.value for x in app.header]==[decision]
    metrics={x.label:x.value for x in app.metric}
    assert metrics['Raw classifier spoof probability']==ui.percentage(r['spoof_probability'])
    assert metrics['Saved classifier threshold']==f"{r['decision_threshold']:.6f}"
    assert len(app.get('json'))==0
    assert predict.call_count==segment.call_count==1
    assert plt.get_fignums()==original_figures
    assert path.read_bytes()==model_bytes and joblib.hash((r,segments,b))==before
    if decision=='Uncertain':
        messages=[x.value for x in app.warning]
        assert messages[0]=='The system abstained because this recording did not meet all calibrated reliability conditions.'
        assert messages[1:5]==ui.reason_messages(r)
    assert len(app.get('download_button'))==3


def test_empty_and_malformed_upload_never_predict(tmp_path,monkeypatch):
    from streamlit.testing.v1 import AppTest
    predict=Mock(side_effect=AssertionError('Must not infer'))
    monkeypatch.setattr(inference,'predict_recording_with_reliability',predict)
    empty=AppTest.from_string(app_source(tmp_path/'missing')).run()
    assert not empty.exception and not empty.error
    bad=AppTest.from_string(app_source(tmp_path/'missing',b'not audio')).run()
    assert not bad.exception and len(bad.error)==1
    assert 'valid, non-empty WAV or FLAC' in bad.error[0].value
    assert predict.call_count==0
