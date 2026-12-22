# Reconstruction completion checklist

## Implemented

- Official resumable LA archive download, MD5 verification, path-checked extraction,
  retained source licence/README, and download provenance manifest.
- Five-column local protocol ingestion and deterministic attack-balanced sampling.
- Clean/noisy feature generation with exact 39-feature schema and version metadata.
- Train/validation/test recording-overlap checks and holdout provenance enforcement.
- Anti-aliased resampling and centered residual skewness/kurtosis.
- Vectorized linear-prediction residual calculation.
- Balanced logistic/random-forest selection and efficient F1 threshold search.
- Model feature version, training/validation CSV hashes and runtime versions.
- Global/class covariance references and validation percentile calibration.
- Measured and shared waveform perturbation policy for calibration and inference.
- Explicit silence abstention, reliability reasons and perturbation score display.
- Exact logistic feature contributions; explicit unsupported notice for random forest.
- Overlapping segment diagnostics with end-aligned tail coverage and CSV export.
- Binary, selective and full waveform evaluation; paired noise robustness evaluation.
- Complete rebuild command and machine-readable run status.
- Updated app model handling, upload bounds, documentation and dependency snapshot.
- Integration, regression and Streamlit rendering tests (23 tests passed).

## Completed real-data execution

The complete official LA archive was downloaded, MD5-verified and extracted in
`data/raw/asvspoof2019`. The real-data rebuild completed all seven stages:
training features, validation features, holdout features, baseline training,
measured calibration, full reliability evaluation and noise robustness evaluation.
The trained application model is `models/reliability_model_v3.joblib`.

See `reports/rebuild_summary.md`, `reports/rebuild_run.json`,
`reports/app_smoke_test.json` and the generated metrics CSVs for evidence.
The actual model and a held-out FLAC also passed a Streamlit rendering smoke test.
Historical `reports/reliability_metrics.csv` remains unchanged.

## Not recoverable or not established by implementation

The original deleted model bytes, exact historical sample membership and external
consumer recordings are unavailable. The manuscript is preserved as historical
material. New training produces a new model, not a byte-identical reconstruction.
Contemporary-generator and consumer-channel accuracy require new representative
labelled datasets; software tests do not establish those research results.
