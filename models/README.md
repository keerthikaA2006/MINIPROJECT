# Model artifacts

`best_model.joblib` is the newly trained logistic regression classifier. `reliability_model_v2.joblib` contains the same classifier plus the required v2 reliability metadata, calibrated from training references and validation quantiles with 300 matched clean/20-dB pairs. The Streamlit app uses the v2 bundle.

Both load successfully and retain exactly 39 ordered feature names. All limits are finite positive Python floats. SHA-256 hashes, byte sizes and classifier-preservation evidence are in `../reports/production_verification.json`.

`reliability_model_v3.joblib` is retained from the preceding reconstruction. It is not used by the current application. Deleted original model weights could not be recovered; current weights come from the documented local training run.
