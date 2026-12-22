# Reconstruction checkpoint report

**Verdict: READY FOR FULL EXTRACTION.** Full extraction and production training/calibration have not been run at this checkpoint. The required v2 production bundle is absent. Parts 18 and 20 of the supplied request explicitly require stopping here for approval.

## 1. Dataset paths

Dataset root: `C:\mini project\Voice_Deepfake_Detection_Reconstructed\data\raw\asvspoof2019\LA`

- train audio: `C:\mini project\Voice_Deepfake_Detection_Reconstructed\data\raw\asvspoof2019\LA\ASVspoof2019_LA_train\flac`
- train protocol: `C:\mini project\Voice_Deepfake_Detection_Reconstructed\data\raw\asvspoof2019\LA\ASVspoof2019_LA_cm_protocols\ASVspoof2019.LA.cm.train.trn.txt`
- dev audio: `C:\mini project\Voice_Deepfake_Detection_Reconstructed\data\raw\asvspoof2019\LA\ASVspoof2019_LA_dev\flac`
- dev protocol: `C:\mini project\Voice_Deepfake_Detection_Reconstructed\data\raw\asvspoof2019\LA\ASVspoof2019_LA_cm_protocols\ASVspoof2019.LA.cm.dev.trl.txt`
- eval audio: `C:\mini project\Voice_Deepfake_Detection_Reconstructed\data\raw\asvspoof2019\LA\ASVspoof2019_LA_eval\flac`
- eval protocol: `C:\mini project\Voice_Deepfake_Detection_Reconstructed\data\raw\asvspoof2019\LA\ASVspoof2019_LA_cm_protocols\ASVspoof2019.LA.cm.eval.trl.txt`

## 2. Counts and attack IDs

| Partition | Audio files | Protocol rows | Bonafide | Spoof | Attacks |
|---|---:|---:|---:|---:|---|
| train | 25380 | 25380 | 2580 | 22800 | A01-A06 |
| dev | 24986 | 24844 | 2548 | 22296 | A01-A06 |
| eval | 71933 | 71237 | 7355 | 63882 | A07-A19 |

All 122,299 FLAC headers were read: mono, 16 kHz, zero header failures. No missing protocol audio, duplicate IDs or malformed protocol rows. Dev has 142 and eval 696 files outside their CM protocols; selection uses protocol-listed recordings only. Dataset file metadata fingerprint was unchanged after repairs and smoke extraction. This is a metadata comparison, not a new full-audio-content checksum. The previous download verified the official archive MD5.

## 3. Initially missing required files

Required helper scripts missing initially: `check_dataset.py`, `check_audio_sample.py`, `extract_dataset_features.py`, `generate_noise_features.py`, `combine_feature_sets.py`, and `evaluate_reliability.py` under `scripts/`. All thirteen dedicated test modules listed below were absent. The requested documentation/demo directories and v2 reliability bundle were absent. Separate clean/noisy feature CSVs were absent; existing combined features and a v3 model did not satisfy the requested v2 reconstruction.

## 4. Files created

- `data/demo/README.md`
- `data/features/smoke_train_features.csv`
- `docs/README.md`
- `docs/checkpoint_initial_inventory.json`
- `docs/full_regeneration_commands.ps1`
- `docs/historical_reliability_metrics.csv`
- `docs/historical_results.md`
- `docs/prior_v3_implementation_status.md`
- `pytest.ini`
- `reports/dataset_audit_checkpoint.json`
- `reports/preservation_checkpoint.json`
- `reports/smoke_extraction_checkpoint.json`
- `reports/smoke_validation_checkpoint.json`
- `scripts/check_audio_sample.py`
- `scripts/check_dataset.py`
- `scripts/combine_feature_sets.py`
- `scripts/evaluate_reliability.py`
- `scripts/extract_dataset_features.py`
- `scripts/generate_noise_features.py`
- `src/artifacts.py`
- `src/validation.py`
- `tests/test_calibrate_reliability.py`
- `tests/test_combine_feature_sets.py`
- `tests/test_evaluate_model.py`
- `tests/test_evaluate_reliability.py`
- `tests/test_extract_dataset_features.py`
- `tests/test_feature_extraction.py`
- `tests/test_inference.py`
- `tests/test_modeling.py`
- `tests/test_noise_features.py`
- `tests/test_preprocessing.py`
- `tests/test_reliability.py`
- `tests/test_train_baselines.py`
- `tests/test_wiener_hopf.py`
- `docs/checkpoint_report.md` (this report)
- `reports/checkpoint_changes.json` (inventory comparison)

Scratch test data and Python caches are excluded. Inventory comparison uses the captured initial inventory; no Git checkout/client was available.

## 5. Files modified

- `.gitignore`
- `IMPLEMENTATION_STATUS.md`
- `README.md`
- `app.py`
- `models/README.md`
- `reports/README.md`
- `scripts/calibrate_reliability.py`
- `scripts/evaluate_model.py`
- `scripts/evaluate_robustness.py`
- `scripts/generate_features.py`
- `scripts/rebuild_project.py`
- `scripts/train_baselines.py`
- `src/dataset.py`
- `src/evaluation.py`
- `src/feature_extraction.py`
- `src/inference.py`
- `src/modeling.py`
- `src/perturbations.py`
- `src/preprocessing.py`
- `src/reliability.py`
- `src/wiener_hopf.py`
- `tests/conftest.py`
- `tests/test_pipeline.py`

Repairs cover finite/shape/type validation, canonical 39-feature schemas, regularized numerical solves, deterministic waveform augmentation, split/provenance checks, protected atomic outputs, exact v2 calibration and four-gate inference, CSV selective evaluation, explanatory Streamlit displays, and offline regression tests. Public legacy entry points remain where compatible. Old v3 artifacts are rejected for v2 inference rather than silently relabeled.

## 6. Dependencies

No dependencies were installed or changed during this checkpoint. `pip check` reported no broken requirements. Installed versions:

- python: `3.13.14`
- numpy: `2.5.2`
- scipy: `1.18.1`
- pandas: `3.0.5`
- scikit-learn: `1.9.0`
- joblib: `1.5.3`
- matplotlib: `3.11.1`
- streamlit: `1.63.0`
- soundfile: `0.14.0`
- datasets: `5.0.1`
- pytest: `9.1.1`

## 7. Compilation

`python -m compileall -q app.py src scripts tests` passed (exit 0).

## 8. Offline tests

Exact final summary: **185 passed, 116 warnings in 18.61s**. Warnings originate from joblib NumPy shape-assignment deprecation. Tests include mathematical invariants, malformed inputs, schema/order guards, no-overwrite/partial-output behavior, matched calibration pairs, unchanged classifier, all four gates, CSV evaluation, and Streamlit AppTest. No production training data are needed by tests.

The sandbox denied access to pytest-created temporary directories; the same offline test suite completed using approved escalation. Test temporary directories are configured inside this project.

## 9. Real-audio smoke extraction

Command:

```powershell
.\.venv\Scripts\python.exe -m scripts.extract_dataset_features --dataset-root data/raw/asvspoof2019/LA --partition train --per-class 2 --output data/features/smoke_train_features.csv
```

Output: `data/features/smoke_train_features.csv`. Success: bonafide=2, spoof=2; failed=0. Elapsed 5.182 seconds including process startup. Independent CSV validation confirmed 4 unique train recordings, 2 labels per class, exactly 39 ordered finite numeric features, and existing source audio paths.

Size: 4499 bytes. SHA-256: `4f56073a512c4edd304cbc767b4bf49873a09ac544523ef603531a893d59f254`.

## 10. Remaining artifacts

- Separate clean training/validation CSVs and deterministic 20-dB augmentation CSVs.
- Regenerated combined training (1,800 rows), validation (900 rows), and unseen A07-A19 holdout (400 rows).
- Regenerated `best_model.joblib`, required `reliability_model_v2.joblib`, and v2 matched-pair calibration measurements.
- New validation/test/selective metrics, prediction/decision CSVs, final artifact hashes and production app verification.
- Original demo audio was not recovered. No recordings or production results were fabricated.

Sixteen existing model, feature, numeric report and manuscript artifacts were verified unchanged; hashes and sizes are in `reports/preservation_checkpoint.json`. The existing best model loads and has 39 feature names, but that does not substitute for the requested v2 regeneration. Historical results, including genuine WhatsApp classified as spoof and VoiceMaker AI classified as bonafide, are preserved separately in `docs/historical_results.md`.

## 11. Exact proposed full-regeneration commands

The following script is also saved at `docs/full_regeneration_commands.ps1`. It stops at the first failed command. Commands have NOT been executed. Existing default combined CSVs, best model and evaluation reports are intentionally replaced only in the approved next phase. The historical reliability CSV has a separate preserved copy. Fresh intermediate outputs refuse overwrite; review partial outputs before any rerun.

```powershell
# Proposed commands only. Run from the project root AFTER checkpoint approval.
$ErrorActionPreference = "Stop"
$python = ".\.venv\Scripts\python.exe"
$datasetRoot = "data/raw/asvspoof2019/LA"
function Invoke-ProjectPython {
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Python command failed; regeneration stopped." }
}
Invoke-ProjectPython -m scripts.extract_dataset_features --dataset-root $datasetRoot --partition train --per-class 600 --attack-ids A01 A02 A03 A04 A05 A06 --output data/features/train_clean_features.csv
Invoke-ProjectPython -m scripts.extract_dataset_features --dataset-root $datasetRoot --partition dev --per-class 300 --attack-ids A01 A02 A03 A04 A05 A06 --exclude-csv data/features/train_clean_features.csv --output data/features/validation_clean_features.csv
Invoke-ProjectPython -m scripts.generate_noise_features --clean-csv data/features/train_clean_features.csv --per-class 300 --snr-db 20 --seed 42 --output data/features/train_noise_20db_features.csv
Invoke-ProjectPython -m scripts.generate_noise_features --clean-csv data/features/validation_clean_features.csv --per-class 150 --snr-db 20 --seed 42 --output data/features/validation_noise_20db_features.csv
Invoke-ProjectPython -m scripts.combine_feature_sets --inputs data/features/train_clean_features.csv data/features/train_noise_20db_features.csv --output data/features/train_features.csv --overwrite
Invoke-ProjectPython -m scripts.combine_feature_sets --inputs data/features/validation_clean_features.csv data/features/validation_noise_20db_features.csv --output data/features/validation_features.csv --overwrite
Invoke-ProjectPython -m scripts.extract_dataset_features --dataset-root $datasetRoot --partition eval --per-class 200 --attack-ids A07 A08 A09 A10 A11 A12 A13 A14 A15 A16 A17 A18 A19 --exclude-csv data/features/train_features.csv --exclude-csv data/features/validation_features.csv --output data/features/final_test_v2_features.csv --overwrite
Invoke-ProjectPython -m scripts.train_baselines --overwrite
Invoke-ProjectPython -m scripts.calibrate_reliability --clean-validation-csv data/features/validation_clean_features.csv --noisy-validation-csv data/features/validation_noise_20db_features.csv --overwrite
Invoke-ProjectPython -m scripts.evaluate_model --overwrite
Invoke-ProjectPython -m scripts.evaluate_reliability --overwrite
Invoke-ProjectPython -m compileall -q app.py src scripts tests
Invoke-ProjectPython -m pytest -q
# Verify v2 bundle, model/report hashes and app behavior before declaring READY.
Invoke-ProjectPython -m streamlit run app.py
```

The 600 clean validation recordings contain A01-A06 attacks. Augmentation selects 150 per class, producing exactly 300 matched clean/20-dB calibration pairs. Holdout A07-A19 recordings do not set thresholds. After generation, verify v2 metadata, 39-feature order, finite positive Python-float limits, unchanged classifier during calibration, finite readable reports, hashes/sizes and the app before declaring READY.

## 12. Estimated runtime and storage

Estimated full regeneration: **10-25 minutes** on this machine, based on the preceding local build and current smoke timing; actual time depends on audio duration and disk/CPU load. The 5.182-second cold smoke includes startup and protocol scanning and should not be linearly extrapolated. Expected new/replaced CSV, model and report outputs: roughly **10-30 MB**; reserve **100 MB** additional working space. No audio duplication or dataset download is proposed. Existing extracted dataset plus archive occupy about **15.30 GB** (7.66 GB extracted, 7.64 GB archive). Audit found approximately **242.77 GB free**.

## 13. Readiness and approval

**READY FOR FULL EXTRACTION**, not fully ready for production inference. Compilation, offline tests and real-audio smoke validation passed. Approval is requested solely because the supplied request explicitly sets this checkpoint before expensive full extraction and production regeneration.
