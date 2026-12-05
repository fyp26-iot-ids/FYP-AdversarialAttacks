# Portable Windows Fold 1 handoff

The runner now finds the project root from its own location. Any Windows drive/folder is supported, including paths containing spaces, provided the relative folder structure stays the same. Linux/macOS remain unsupported by the Windows Job Object/PowerShell supervisor.

## What Zainab must give Haseeb/Luqman

1. The reviewed current source files, not just the old GitHub commit: pre_processing/preprocess.py, pre_processing/preprocess_shared.py, Model/pipeline.py and their package files.
2. The baseline folder's configuration.json, runner.py, runner_support.py, monitoring.py, portable_paths.py, launch_background.ps1, all test scripts, plans and reports. Do not copy .venv, supervisor.lock, lock_owner.json, STOP_REQUESTED, launch/run/attempt/archive runtime folders or another machine's process IDs into a fresh handoff. Keep the originals on the source machine.
3. Every exact input listed in configuration.json under inputs, mapped relative to the old D:/FYP-AdversarialAttacks root. See handoff_inputs.json for the explicit relative paths, expected sizes and SHA-256 values. This includes all five v3 preprocessors/validation artifacts; full_fold_preparation_v1 clean_storage.npy, labels.npy and reconstruction.json; required v1 mappings; reconciliation reports; historical metrics and pinned source files. No raw dataset, outer validation or final-test data is required by this pilot.
4. README.md and this PORTABLE_HANDOFF.md. Transfer large inputs through trusted shared storage/USB, not ordinary Git. The model_results directory is Git-ignored, so cloning alone does not deliver these files. Only load trusted joblib files after hash verification.

Keep files in the same relative folders. Example destination: C:\Users\Haseeb\FYP Project. The old absolute paths remain in configuration.json as provenance; portable_paths.py maps only that known original root to the new root. There is no fallback to D:. Sizes and SHA-256 are checked every time, even when verify_inputs(False) is called. Copy-induced timestamp differences are accepted; hashes are never skipped. Do not regenerate or edit the configuration or saved preprocessors to fix a mismatch. Hashing several GiB adds preflight time.

## Environment and validation

Use Windows with at least 16 GB RAM for the proposed higher-memory pilot. Create a NEW local .venv with exactly Python 3.13.15 and the versions in configuration.json (numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, lightgbm 4.7.0, joblib 1.6.0, psutil 7.2.2). These are the recorded pins, not a guarantee they are available on your package index. If unavailable, obtain the original trusted package/environment provenance; do not silently substitute versions. Root requirements.txt alone is not sufficient.

From your chosen project root, after creating the approved .venv:

```powershell
.\.venv\Scripts\python.exe -B .\model_results\toniot_v3_lightgbm_baseline_v1\portable_paths.py
.\.venv\Scripts\python.exe -B .\model_results\toniot_v3_lightgbm_baseline_v1\portability_tests.py
.\.venv\Scripts\python.exe -B .\model_results\toniot_v3_lightgbm_baseline_v1\monitoring_tests.py
.\.venv\Scripts\python.exe -B .\model_results\toniot_v3_lightgbm_baseline_v1\shutdown_reporting_tests.py
.\.venv\Scripts\python.exe -B .\model_results\toniot_v3_lightgbm_baseline_v1\runner.py
```

The first command verifies all transferred input content without training or importing saved models. The last command is preflight only. Stop on any mismatch. Full production input verification was not executed as part of the portability tests; the receiver must run these checks against the transferred files.

## Important: portability does NOT resolve the memory blocker

This update leaves all current safeguards unchanged: startup available RAM 2,000 MiB, runtime reserve 800 MiB, worker RSS 1,000 MiB, disk reserve 20 GiB. The requested higher-memory settings (6,144 / 2,048 / 3,072 MiB) still require a separately reviewed and tested update. Merely using a bigger laptop will not bypass the old 1,000 MiB worker stop threshold. Do not launch training until that update, resource preflight and explicit pilot authorization are complete.

After those gates are satisfied, run ONLY Fold 1 in the background:

```powershell
.\model_results\toniot_v3_lightgbm_baseline_v1\launch_background.ps1 -StartTraining -Mode Pilot -Fold 1
```

The launcher uses the local project's .venv and safely quotes the runner path. Keep the laptop awake. Check status.json, the current attempts/fold_1_UUID stages.jsonl/resources.jsonl/resources.json, and launches/RUN_ID logs. No active chat is needed. Do not run main.py or use -Mode Run. Stop after Fold 1 for review.

Expected training rows: 12,800,301; validation rows: 3,200,075. Preserve all 23 predictors, saved train-only preprocessing, class weights, 300 estimators, seed, thread count and threshold 0.5. Six residual overlap occurrences remain across v3 (five in Fold 1, one in Fold 3). This is not zero-overlap evaluation. No completed baseline fold exists in the reviewed handoff.

The portability helper is included in completion code hashes. Existing results from different runner code are not silently reusable; resume validation must pass. Do not import old process ownership records. Preserve original failure evidence separately. No dataset, assignment, preprocessor, model parameter or resource threshold is changed by this update.
