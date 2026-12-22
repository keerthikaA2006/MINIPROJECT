# Completed reconstruction

**READY.** Full regeneration was explicitly approved and completed. The project runs locally with the requested v2 reliability design. The earlier smoke checkpoint is superseded.

## Launch

Double-click `Start_Project.cmd`, or open http://localhost:8501 while the server is running. Upload WAV/FLAC audio. The app shows all three outcomes, raw probabilities, four reliability checks and rejection reasons, audio metadata, waveform, LPC summaries, frame prediction gain, exact logistic contributions, perturbation scores and downloadable segment scores.

## Completed outputs

Balanced training: 1,200 clean + 600 deterministic 20-dB noisy rows. Balanced validation: 600 clean + 300 noisy rows. Calibration: 300 matched validation pairs. Unseen evaluation: 400 clean A07-A19 recordings, disjoint from A01-A06 training/development. No new dataset download or raw-audio modification occurred.

Both baseline candidates were trained and selected using validation data. Logistic regression won; the classifier was unchanged by reliability calibration. Exact decision threshold: `0.4469273817364971`. V2 reliability limits:

- global: `9.490223983554538`
- stability: `0.5204228410028058`
- bonafide: `9.680422671680292`
- spoof: `9.422732180821082`

## Newly measured evaluation

| Measurement | Result |
|---|---:|
| Validation classifier accuracy | 91.11% |
| Unseen classifier accuracy | 81.50% |
| Unseen F1 | 80.21% |
| Unseen ROC-AUC | 0.885225 |
| CSV global/class policy accepted accuracy | 85.42% |
| CSV global/class coverage | 72.00% |
| Full waveform four-gate accepted accuracy | 86.02% (240/279) |
| Full waveform coverage | 69.75% (279/400) |
| Full waveform abstentions | 121/400 |
| Full waveform accepted errors | 39/279 |
| Raw classifier accuracy under 20-dB noise | 80.25% |

CSV-only policy results omit perturbation stability. Full waveform results include it. Accepted-case accuracy applies only to accepted recordings, not the whole dataset. Historical numbers remain separate and were not used as fixed thresholds.

## Verification

- Compilation passed; offline test summary: **185 passed, 116 warnings in 18.80s**. Warnings are joblib/NumPy deprecations.
- Both models load; v2 metadata, 39-feature order and finite positive Python-float limits checked.
- Every original base bundle entry, including classifier weights, is preserved in the calibrated bundle.
- Feature shapes, balanced labels, recording-level split separation and finite current numeric reports checked.
- Real-audio AppTest rendered Likely Bonafide, Likely Spoof and Uncertain without app errors. Initial upload screen also passed.
- Local server health endpoint and homepage returned HTTP 200. Automated rendering checks were performed; no manual browser screenshot review was available.
- Raw dataset metadata fingerprint and protocol hashes unchanged after full regeneration.
- No dependency installation was needed. Existing locked dependency versions are documented in the checkpoint report.

The production extraction/training/calibration/CSV-evaluation stages took 144.03 seconds. Additional waveform, noise, application and test checks completed separately. All stage exit codes were zero. PowerShell script execution policy prevented direct `.ps1` execution, so the equivalent commands ran through the Python orchestrator without changing that policy. AppTest needed approved access to project-local temporary files.

## Final artifact hashes and sizes

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `models/best_model.joblib` | 30715 | `f8e00e06f70a549bca60908fd9ab288c2fa936ed1d1060f0ad203826fecb23b1` |
| `models/reliability_model_v2.joblib` | 71492 | `e668792db6084f0512002546529a65e98a02ae594e2523a78768f4cd9a14e9a6` |
| `reports/validation_metrics.csv` | 402 | `84a22a614315f1923f51aab6cae2a1b6bfc992fd1045bcec956f54642ad21b89` |
| `reports/test_metrics.csv` | 157 | `742e1c75d83019b6d82c61ee6dab51af8a1d43b1cf8a2ef9c0ac16fbe158222c` |
| `reports/test_predictions.csv` | 15241 | `8b5886403b02a1adc610ef54076777e0af10c4128c2ac2cdaebb4e292a6cada9` |
| `reports/reliability_metrics.csv` | 606 | `7ef9f05e9f07f10f11dbefafb070454fe5af86a1091f9e7e3380b05b0d12ed3b` |
| `reports/reliability_decisions.csv` | 59483 | `f1b543efef587205ff9302093ae31a28562f2d9e61e1748769364bb1f7b4d381` |
| `reports/stability_calibration_v2.csv` | 22566 | `8293d22b23811fe59199f7fa8056a67e3b07e814570d985016d9fabd446852c7` |
| `reports/waveform_test_metrics.csv` | 157 | `742e1c75d83019b6d82c61ee6dab51af8a1d43b1cf8a2ef9c0ac16fbe158222c` |
| `reports/waveform_test_predictions.csv` | 74856 | `1e3d9bce2995f1f629c1369ad800b36deb9ffe2cdaf685f74f0b89fd4bf713f0` |
| `reports/waveform_reliability_metrics.csv` | 751 | `bf719e4ef50d3c15d913278f9952b9fc505374cb43d0393690471f80e5b6cfbe` |
| `reports/robustness_metrics.csv` | 302 | `747c1907e1bcbb2f0cb7e44f861c0ecaa41187d7832a2e86b18402fb813b884a` |
| `reports/robustness_predictions.csv` | 35363 | `3aa9ab7b6118dc9b9d3704ed52d4496a73194681566dfc5061f6b122ac305f14` |

Machine-readable evidence: `reports/production_verification.json`, `reports/production_verification_exit.json`, `reports/server_verification.json`, `reports/dataset_preservation_final.json`, `reports/full_regeneration_run.json`. Exact generation commands are in `docs/full_regeneration_commands.ps1`, with additional waveform/robustness verification commands in README.

## Faithfulness and remaining limitations

The requested architecture, 39-feature pipeline, four-gate v2 decisions and explanations are functioning. The deleted original source, weights and demo recordings cannot be guaranteed byte-for-byte identical; no substitutes were presented as recovered originals. The original manuscript and historical metrics/failure descriptions remain preserved. Genuine WhatsApp and VoiceMaker examples previously fooled the historical model; those recordings were not available for a new evaluation and no thresholds were tuned against them. This benchmark model can still confidently misclassify unfamiliar audio. No required implementation or training step remains pending.
