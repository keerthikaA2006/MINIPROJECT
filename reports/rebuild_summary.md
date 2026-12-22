# Rebuilt model results

Completed: 2026-09-13T17:17:15.876642+00:00

These are newly computed results from this reconstruction. They are not the historical manuscript results.

## Data and provenance

- Official ASVspoof 2019 LA archive: 7,640,952,520 bytes; 122,299 FLAC files extracted.
- Extracted archive contents: 7,655,650,274 bytes.
- Source: https://zenodo.org/records/6906306
- Verified archive MD5: `30c98f11d8b2bc21f2c257bfd78bb5c5`.
- Dataset: `data/raw/asvspoof2019/LA` (complete archive retained alongside it).
- Training: 1,200 unique recordings plus 600 noisy copies; 1,800 rows, balanced classes; A01-A06.
- Validation: 600 unique recordings plus 300 noisy copies; 900 rows, balanced classes; A01-A06.
- Holdout: 400 unique clean recordings, 200 per class; A07-A19.
- No recording-ID or speaker-ID overlap between any of the three selected splits.
- Selection seed: 42; round-robin attack-family sampling. Exact selected IDs are retained in feature CSVs.
- Feature version: 2. Reliability version: 3. All thresholds fixed before holdout evaluation.

## Selected model

- Model: logistic_regression.
- Spoof decision threshold: 0.332786.
- Selection criterion: validation F1, with validation ROC-AUC as the model tiebreaker.
- Exact logit contributions are available for this selected logistic classifier.

| Model | Validation accuracy | Validation F1 | Validation ROC-AUC |
|---|---:|---:|---:|
| logistic_regression | 89.78% | 90.06% | 0.9597 |
| random_forest | 90.00% | 90.00% | 0.9673 |

## Holdout classification

- Accuracy: 80.50%; precision: 82.80%; spoof recall: 77.00%; F1: 79.79%.
- ROC-AUC: 0.8806; nearest-ROC-point EER estimate: 19.00%.
- Confusion counts: TN=168, FP=32, FN=46, TP=154.

## Reliability policies

| Policy | Coverage | Accuracy among accepted | Accepted correct / total | Errors rejected |
|---|---:|---:|---:|---:|
| classifier_only | 100.00% | 80.50% | 322/400 | 0/78 |
| global_gate | 92.50% | 80.81% | 299/370 | 7/78 |
| global_class_gate | 73.25% | 84.98% | 249/293 | 34/78 |
| full_waveform_gate | 72.00% | 85.42% | 246/288 | 36/78 |

Stability was measured on 600 clean validation waveforms with all four shared perturbations.
The 95th-percentile maximum probability-change limit is 0.633479.
Global distance limit: 9.523396; bonafide class limit: 9.694271; spoof class limit: 9.503308.

The full policy rejected 112 recordings, including 36 classifier errors and 76 correct predictions. It still accepted 42 incorrect predictions. These measurements do not establish generalization to modern consumer generators or recording channels.

## Paired robustness evaluation

| Condition | Recordings | Accuracy | Spoof recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| clean | 400 | 80.50% | 77.00% | 79.79% | 0.8806 |
| noise_20db | 400 | 79.25% | 86.50% | 80.65% | 0.8918 |

Robustness uses the same 400 holdout recordings with deterministic 20 dB Gaussian noise and the saved threshold. It evaluates classification, not a newly calibrated reliability policy.

## Software verification

- 23 automated tests passed, including end-to-end fixture training and Streamlit rendering.
- The complete real-data rebuild succeeded; see `rebuild_run.json`.
- A Streamlit smoke test loaded the actual model and a real held-out FLAC, rendering the decision, explanations and segment scores; see `app_smoke_test.json`.
- Installed dependency consistency check passed. NumPy/joblib emit dependency deprecation warnings in tests.
- Exact direct-dependency versions are recorded in `requirements-lock.txt`; model bundles also store runtime versions and training/validation CSV hashes.

## Interpretation

This is a working research screening prototype. The holdout is a balanced, selected 400-recording subset, not the full evaluation corpus. New sample membership, corrected feature statistics and measured perturbation calibration differ from the historical experiment, so changes in results cannot be attributed to code fixes alone.

The original deleted model bytes and exact historical sample selection remain unrecoverable. The existing manuscript and historical reliability_metrics.csv are preserved. No accuracy claim is made for external contemporary consumer audio.
