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
