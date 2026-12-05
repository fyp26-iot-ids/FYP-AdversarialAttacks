# Collaboration checkpoint files

Current code and compact evidence are in Git. Binary inputs below remain in the shared Drive model_results copy. Keep their exact relative paths. Do not copy old runtime locks, attempts, launches or a virtual environment. Do not overwrite newer Git code/configuration with an older Drive copy.

## Required files supplied separately

| Relative path | Bytes | SHA-256 |
|---|---:|---|
| `model_results/group_aware_folds_v3/post_preprocessing_overlap/fold_1/preprocessor.joblib` | 2057 | `446425cd7d965bd565ea27f3b9e7f9ee8416018af2a2a89b7121f95ecbc44b5e` |
| `model_results/group_aware_folds_v3/post_preprocessing_overlap/fold_2/preprocessor.joblib` | 2041 | `041f5ac600dc375dabef62d6dd84cb187e0beadade6e6136ff091ee949b10b31` |
| `model_results/group_aware_folds_v3/post_preprocessing_overlap/fold_3/preprocessor.joblib` | 2041 | `0e29b66b4ca866185f57cb15b5ce081e7bc0c6ffed5726b0b4c1520bde81b368` |
| `model_results/group_aware_folds_v3/post_preprocessing_overlap/fold_4/preprocessor.joblib` | 2073 | `29b2089d3821b6345c65e92acd9e15ca71377b99d0a1d3ee9926d8dae1ed786f` |
| `model_results/group_aware_folds_v3/post_preprocessing_overlap/fold_5/preprocessor.joblib` | 2073 | `6b4a007865d47dda0a2b06144adb70ad0aff4394f7f013e1b56232c6519b8c4e` |
| `model_results/group_aware_folds_v3/fold_assignments.npy` | 16000504 | `d7d3f287327bdad5e7b4d5f329dda748abc9a86211c5cfe2149134d8d55e5951` |
| `model_results/group_aware_folds_v3/group_fold.npy` | 11394227 | `56c8bb538da1de7d9c0d677b161ea1e2df2cbb70ad8e25f9b2b29dd8fad7aae0` |
| `model_results/full_fold_preparation_v1/clean_storage.npy` | 2944069312 | `f166f5f73ea79fd1f32f1f4204272326f5eafa7bbd8622b68dd1e1ca51870eee` |
| `model_results/full_fold_preparation_v1/labels.npy` | 16000504 | `870f8545656f89a21545659c3c69c7493ecf903a8ad83fc535f8f88e6e3450da` |
| `model_results/group_aware_folds_v1/row_group_ids.npy` | 64001632 | `a14d2b43993493cf4d5fa0c836a06fc66ab60243f7981216a9b4e1c0a7a6eaf9` |
| `model_results/group_aware_folds_v1/source_row_ids.npy` | 64001632 | `1702ed913efaf8a0b78ce9b47c8ad4a831a74468c4de865edec0206ca7768968` |

Verify all 44 manifest inputs from the project root before any model load:

```powershell
.\.venv\Scripts\python.exe -B .\model_results\toniot_v3_lightgbm_baseline_v1\portable_paths.py
```

Use PORTABLE_HANDOFF.md for environment setup and the resource blocker. The unchanged 1,000 MiB RSS threshold still prevents the requested higher-memory pilot. This checkpoint does not authorize training. No final-test data is required.

## Explicit checkpoint selection

- `Model/pipeline.py`
- `README.md`
- `investigations/fold_balance/memory_test.py`
- `investigations/fold_local_baseline/README.md`
- `investigations/fold_local_baseline/pipeline.py`
- `investigations/fold_local_baseline/smoke.py`
- `investigations/fold_local_baseline/test_pipeline.py`
- `investigations/full_fold_preparation/prepare.py`
- `investigations/full_fold_preparation/resume.py`
- `investigations/full_fold_preparation/test_resume.py`
- `investigations/seasonality_balance/README.md`
- `investigations/seasonality_balance/audit.py`
- `model_results/Raw_DATASET/metrics.json`
- `model_results/baseline_metadata_reconciliation_v1/evidence.json`
- `model_results/baseline_metadata_reconciliation_v1/reconciliation_report.md`
- `model_results/full_fold_preparation_v1/reconstruction.json`
- `model_results/group_aware_folds_v1/source_file_ranges.json`
- `model_results/group_aware_folds_v3/assignment_report.md`
- `model_results/group_aware_folds_v3/correction_inputs.json`
- `model_results/group_aware_folds_v3/fold_counts.csv`
- `model_results/group_aware_folds_v3/new_collisions.json`
- `model_results/group_aware_folds_v3/post_preprocessing_overlap/fold_1/config.json`
- `model_results/group_aware_folds_v3/post_preprocessing_overlap/fold_1/matching_vectors.jsonl`
- `model_results/group_aware_folds_v3/post_preprocessing_overlap/fold_1/overlap.json`
- `model_results/group_aware_folds_v3/post_preprocessing_overlap/fold_2/config.json`
- `model_results/group_aware_folds_v3/post_preprocessing_overlap/fold_2/matching_vectors.jsonl`
- `model_results/group_aware_folds_v3/post_preprocessing_overlap/fold_2/overlap.json`
- `model_results/group_aware_folds_v3/post_preprocessing_overlap/fold_3/config.json`
- `model_results/group_aware_folds_v3/post_preprocessing_overlap/fold_3/matching_vectors.jsonl`
- `model_results/group_aware_folds_v3/post_preprocessing_overlap/fold_3/overlap.json`
- `model_results/group_aware_folds_v3/post_preprocessing_overlap/fold_4/config.json`
- `model_results/group_aware_folds_v3/post_preprocessing_overlap/fold_4/matching_vectors.jsonl`
- `model_results/group_aware_folds_v3/post_preprocessing_overlap/fold_4/overlap.json`
- `model_results/group_aware_folds_v3/post_preprocessing_overlap/fold_5/config.json`
- `model_results/group_aware_folds_v3/post_preprocessing_overlap/fold_5/matching_vectors.jsonl`
- `model_results/group_aware_folds_v3/post_preprocessing_overlap/fold_5/overlap.json`
- `model_results/group_aware_folds_v3/post_preprocessing_overlap/results.json`
- `model_results/group_aware_folds_v3/post_preprocessing_overlap_verification_report.md`
- `model_results/group_aware_folds_v3/source_snapshot.json`
- `model_results/group_aware_folds_v3/status.json`
- `model_results/group_aware_folds_v3/supergroups.json`
- `model_results/group_aware_folds_v3/validation_report.json`
- `model_results/toniot_v3_lightgbm_baseline_v1/PORTABLE_HANDOFF.md`
- `model_results/toniot_v3_lightgbm_baseline_v1/configuration.json`
- `model_results/toniot_v3_lightgbm_baseline_v1/corrective_update_report.md`
- `model_results/toniot_v3_lightgbm_baseline_v1/handoff_inputs.json`
- `model_results/toniot_v3_lightgbm_baseline_v1/launch_background.ps1`
- `model_results/toniot_v3_lightgbm_baseline_v1/monitoring.py`
- `model_results/toniot_v3_lightgbm_baseline_v1/monitoring_tests.py`
- `model_results/toniot_v3_lightgbm_baseline_v1/portability_tests.py`
- `model_results/toniot_v3_lightgbm_baseline_v1/portable_paths.py`
- `model_results/toniot_v3_lightgbm_baseline_v1/runner.py`
- `model_results/toniot_v3_lightgbm_baseline_v1/runner_support.py`
- `model_results/toniot_v3_lightgbm_baseline_v1/shutdown_reporting_tests.py`
- `model_results/toniot_v3_lightgbm_baseline_v1/test_runner.py`
- `model_results/toniot_v3_lightgbm_baseline_v1/training_plan.md`
- `model_results/toniot_v3_lightgbm_baseline_v1/validate_preparation.py`
- `pre_processing/preprocess.py`
- `pre_processing/preprocess_shared.py`
