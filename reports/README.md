# Reports and provenance

Current v2 results: `validation_metrics.csv`, `test_metrics.csv`, `test_predictions.csv`, `reliability_metrics.csv`, `reliability_decisions.csv`, `stability_calibration_v2.csv`, `waveform_test_metrics.csv`, `waveform_test_predictions.csv`, `waveform_reliability_metrics.csv`, `robustness_metrics.csv`, and `robustness_predictions.csv`.

CSV-only selective reports exclude perturbation stability. `waveform_reliability_metrics.csv` additionally evaluates the full four-gate policy on all 400 unseen recordings. Production verification and artifact hashes/sizes are in `production_verification.json`. Server checks are in `server_verification.json`; execution stages/timing are in `full_regeneration_run.json`; the offline test summary is in `final_tests.log`.

Files containing `checkpoint` describe the earlier checkpoint. `rebuild_summary.md` and older v3 reports describe the preceding build, not current v2 results. The original historical selective report is preserved at `../docs/historical_reliability_metrics.csv`, with historical results and known failures at `../docs/historical_results.md`. See `../docs/completion_report.md` for the final status.
