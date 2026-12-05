# Fold-local preprocessing correction ? development stage

Historical pipeline and results are preserved. This separate adapter reuses SharedPreprocessor but constructs a fresh instance per raw training fold. Temporary CSVs contain only fold-training rows. Validation is accepted only by transform_only; it cannot update statistics. Artifacts include the processor joblib and explicit medians, scaler state, mappings and 23-feature order. Temporary fit files are removed by TemporaryDirectory.

Run from the project root:

```powershell
.venv/Scripts/python.exe -B investigations/fold_local_baseline/test_pipeline.py
.venv/Scripts/python.exe -B investigations/fold_local_baseline/smoke.py
```

The smoke command refuses to overwrite its output folder. It reuses saved sample_ids.csv from the earlier 16,000-row memory investigation and recovers only those raw training rows in 100,000-row chunks. It uses the original chronological_cv algorithm on this sample; it does not claim to reproduce full-data fold membership. No outer validation/test records are read. No classifier or resampler runs.

The development adapter rejects more than 50,000 raw training rows by default. This is not a production full-scale solution: a bounded-memory materialization path and RAM budget must be reviewed before any full execution. Caller must enforce raw row identity separation; the smoke runner asserts disjoint IDs and strict time separation. Exact final predictor overlap is not yet checked.

## Next stage, not executed

Recover and freeze the original full-data chronological CV assignments from saved training metadata and unchanged split logic. Use identical fold training/validation raw IDs for A and B. If resource limits require a subset, explicitly approve the same subset for both and report the protocol change. Fit all learned preprocessing on each unresampled training fold, then transform both sides. A retains the original distribution and balanced class weights. B uses random oversampling to Normal=ceil(2*Attack/3) and class_weight=None. Preserve all existing LightGBM parameters and threshold 0.5 for the initial comparison; no SMOTENC.

Keep outer validation separate for selection rather than joining it to final training; therefore rerun A under the common corrected protocol instead of presenting the historic A score as a controlled comparison. Freeze model and preprocessing only after validation-based selection, and lock the held-out test manifest. The historic test score has already been observed, so avoid iterative test-driven decisions.

Full sample estimates from the prior memory investigation: roughly 26M resampled rows, with original and resampled mixed-dtype dataframes alone near 5 GiB, excluding temporary copies, LightGBM, OS and neighbors. An 8 GB laptop cannot safely be assumed to support that. Full execution requires explicit approval after a measured memory plan; this stage does not authorize it.

## Attack-stage caveats

No attack or defense code is executed. FGSM/PGD require a differentiable trained model such as a PyTorch MLP, or a documented surrogate/transfer setup; a LightGBM model does not directly provide PyTorch input gradients. A surrogate must use the locked feature semantics and training-only fitted preprocessing. NF-UNSW-NB15 constraints must be based on its actual schema and feature definitions, not the erroneous NF-UNSW label in the current ToN_IoT result file. Port discreteness, counter integrality, categorical validity and inter-feature relationships need explicit constraints. This analysis remains pending baseline selection.
