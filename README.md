# Network TON_IoT: Fold 1 handoff for Haseeb and Luqman

## Current status: setup only until safeguards are updated

The verified dataset is Network TON_IoT (ToN_IoT), with 23 selected Zeek-style predictors and 16,000,376 development rows. Use the reviewed group_aware_folds_v3 assignment. No baseline fold has completed successfully.

The current runner still enforces 2,000 MiB startup available RAM, 800 MiB runtime available RAM and a 1,000 MiB worker RSS threshold. The requested higher-memory pilot requires 6,144 / 2,048 / 3,072 MiB respectively. These requested values are NOT implemented merely by following this README. Do not launch until a separately reviewed safeguard-only update implements them consistently in the worker, supervisor, monitoring module, tests and resource reporting. Do not change LightGBM parameters to make training fit.

Use a Windows machine with at least 16 GB physical RAM, at least 6,144 MiB currently available, and at least 20 GiB free disk reserve. These are safeguards, not a guarantee of completion. Previous interrupted pilots observed worker RSS of 1,350.9 and 1,152.2 MiB; neither measurement is a completed-run peak.

## 1. Get the code and required artifacts

Use branch `zainab-toniot-v3-lightgbm-baseline` in https://github.com/Haseeb-Farooq1/FYP-AdversarialAttacks. Do not push to main. This collaboration checkpoint includes the portable baseline runner, tests, preprocessing fix, investigation code and compact provenance/validation records. Clone this branch for current code; retrieve the 11 required binary inputs separately from Zainab's shared Drive copy. See CHECKPOINT_FILES.md for the exact split. Do not replace current Git code with an older Drive copy.

The runner and launcher now discover the project root automatically on Windows, including paths with spaces. See [the portable handoff guide](model_results/toniot_v3_lightgbm_baseline_v1/PORTABLE_HANDOFF.md) and its exact handoff_inputs.json transfer list. Use your chosen project directory instead of D:\FYP-AdversarialAttacks in the examples below. Other operating systems still require a supervisor portability update.

`model_results/` remains ignored by default; this checkpoint explicitly tracks selected small files. Obtain any missing manifest inputs from the trusted project handoff, using shared storage separately from ordinary Git:

- `model_results/toniot_v3_lightgbm_baseline_v1/`: runner.py, runner_support.py, monitoring.py, launch_background.ps1, configuration.json, all tests, training plan and corrective reports. Do not copy a live process lock or reuse another machine's process ownership as evidence of a running worker.
- Every file named in `configuration.json` under `inputs`. This is the authoritative exact path/hash/size/mtime manifest, including all five saved preprocessors even for the Fold 1 preflight.
- This includes v3 assignment/validation/overlap artifacts, full_fold_preparation_v1 clean_storage.npy, labels.npy and reconstruction.json, v1 row/source mappings, reconciliation evidence, historical metrics, and the pinned preprocessing/model source files.

Retain all research evidence on the source machine. Failed scratch matrices and verbose logs are not needed to launch a fresh attempt. Do not replace the development cache with raw CSVs or reconstruct a new split. The final test and outer-validation datasets are not inputs to this pilot.

Inspect the exact handoff manifest locally:

```powershell
cd D:\FYP-AdversarialAttacks
$cfg = Get-Content .\model_results\toniot_v3_lightgbm_baseline_v1\configuration.json -Raw | ConvertFrom-Json
$cfg.inputs.PSObject.Properties | ForEach-Object { $_.Name }
```

For an individual transferred input, compare its SHA-256 with the corresponding manifest entry:

```powershell
Get-FileHash .\model_results\group_aware_folds_v3\fold_assignments.npy -Algorithm SHA256
```

Expected assignment SHA-256: `d7d3f287327bdad5e7b4d5f329dda748abc9a86211c5cfe2149134d8d55e5951`.

The portable runner requires exact file sizes and SHA-256 hashes on every input check. Transfer timestamps may differ; original mtimes remain unchanged in the provenance manifest. If a file/hash is missing or inconsistent, stop and reconcile with Zainab. Do not rewrite manifests to hide mismatches. Only load joblib preprocessors from the trusted, hash-verified handoff.

## 2. Prepare the environment

The configuration pins Python 3.13.15 and exact package versions. The broad root requirements.txt alone is insufficient. Install that Python version and create a fresh virtual environment on the destination; do not copy .venv from another machine.

```powershell
cd D:\FYP-AdversarialAttacks
# Run only if .venv does not already exist; python must be the approved 3.13.15 interpreter.
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.5.5 pandas==3.1.1 scikit-learn==1.9.1 lightgbm==4.7.0 joblib==1.6.0 psutil==7.2.2
```

These versions are transcribed from the saved configuration, not a claim of availability on your package index. If any exact version cannot be installed, stop and obtain the original trusted environment/package provenance. Do not substitute a nearby version or change configuration.json.

## 3. Read-only checks and synthetic tests

Confirm the branch, code and artifact handoff before proceeding:

```powershell
git branch --show-current
git log -1 --oneline
git status --short
.\.venv\Scripts\python.exe -B -c "import psutil,shutil; a=psutil.virtual_memory().available/2**20; d=shutil.disk_usage('.').free/2**30; print('Available MiB:',a,'Free GiB:',d); assert a>=6144 and d>=20, 'STOP: insufficient resources'"
```

Run monitoring/shutdown tests; these launch only synthetic test activity, not LightGBM training:

```powershell
.\.venv\Scripts\python.exe -B .\model_results\toniot_v3_lightgbm_baseline_v1\monitoring_tests.py
.\.venv\Scripts\python.exe -B .\model_results\toniot_v3_lightgbm_baseline_v1\shutdown_reporting_tests.py
```

After the approved resource-safeguard update and its tests, run the runner without arguments for input verification only:

```powershell
.\.venv\Scripts\python.exe -B .\model_results\toniot_v3_lightgbm_baseline_v1\runner.py
```

This checks input hashes/metadata, package versions, feature order, saved preprocessing and parameter compatibility without fitting a model. Stop on any failure. Current preflight still uses the old guards, so success alone is NOT approval for the higher-memory pilot. Existing completed folds are reusable only after completion-manifest identity and artifact hashes pass; never infer completion from a model file or status alone.

## 4. Launch only Fold 1, after preflight passes and authorization

Haseeb and Luqman should nominate one machine/operator for this pilot; do not start duplicate workers. Keep the machine awake and connected to power. Do not run main.py: it is the legacy pipeline and can evaluate the final test set.

Only after the safeguard update, verified handoff, successful preflight and explicit pilot authorization:

```powershell
cd D:\FYP-AdversarialAttacks
.\model_results\toniot_v3_lightgbm_baseline_v1\launch_background.ps1 -StartTraining -Mode Pilot -Fold 1
```

This runs in the background independently of the chat. Never select `-Mode Run` for this task. Do not weaken guards or automatically retry after failure.

Expected Fold 1 population:

| Partition | Normal | Attack | Total |
|---|---:|---:|---:|
| Training complement | 317,259 | 12,483,042 | 12,800,301 |
| Validation Fold 1 | 79,314 | 3,120,761 | 3,200,075 |

Use the saved Fold 1 training-only preprocessor, all 23 predictors, all rows, the complete historical LightGBM configuration, 300 boosting rounds, seed 42, four native threads and balanced training-only class weights. Attack=1; threshold=0.5. No oversampling, adversarial examples, final-test access or parameter tuning.

## 5. Monitor, stop and review

```powershell
Get-Content .\model_results\toniot_v3_lightgbm_baseline_v1\status.json
.\.venv\Scripts\python.exe -B .\model_results\toniot_v3_lightgbm_baseline_v1\runner.py --status
```

Use the current run ID, not an old IDE tab. Launcher logs live under launches/RUN_ID/. Worker artifacts live under attempts/fold_1_UUID/: status.json, stages.jsonl, resources.jsonl, resources.csv, resources.json and stdout/stderr logs. The monitor identifies the actual interpreter and tracks its process tree. RSS stopping is sampled, not a hard OS memory allocation cap.

To request a cooperative stop:

```powershell
New-Item .\model_results\toniot_v3_lightgbm_baseline_v1\STOP_REQUESTED -ItemType File
```

This marker blocks future runs until deliberately cleared after review. Do not delete locks or kill arbitrary Python processes to restart a run.

Successful output is committed transactionally to fold_1/ with model.txt, metrics.json, confusion_matrix.json, predictions.npy, resource evidence and completion.json. Resume verifies hashes and code/configuration/assignment identities; changed code can make an earlier fold incompatible. Failed or incomplete attempts do not count as completed folds.

Report class counts, metrics, stage runtimes, peak worker RSS, minimum available RAM, disk usage, and completion-integrity results. If it stops, preserve its exact failure reason and evidence. Stop after Fold 1 and wait for review before Folds 2-5. A completed pilot is not a completed five-fold baseline.

## Evaluation limitation

v3 is a documented non-zero-overlap candidate: six residual transformed-vector occurrences remain (five in Fold 1, one in Fold 3), affecting six Attack validation rows and no Normal rows, with no conflicting-label vectors. Do not claim zero-overlap evaluation or negligible score impact. Historical NF-UNSW-NB15 naming was reconciled to Network TON_IoT; historical metrics are not a substitute for this evaluation.

---

## Archived legacy README (preserved for context; not the Fold 1 procedure)

The original instructions below describe the legacy pipeline and contain the historical dataset-name discrepancy. For the verified TON_IoT v3 pilot, follow the handoff above and the reconciliation report instead.

# LightGBM intrusion detection pipeline

This project prepares and trains a LightGBM binary classifier using the single dataset in `Raw_DATASET` (NF-UNSW-NB15). The entry point, `main.py`, processes only this dataset.

## Data and preprocessing

Place `NF-UNSW-NB15-v3.csv` in `Raw_DATASET/`. The preprocessing pipeline divides rows by `FLOW_START_MILLISECONDS` into chronological train (about 70%), validation (about 15%), and test (about 15%) splits. Rows with equal timestamps stay together, so the final proportions can vary slightly.

The pipeline removes IP addresses, flow start/end timestamps, and the original target fields from the model features. Invalid or missing numeric feature values are replaced with zero. The binary `Label` target is stored as `label`; `Attack` is retained as `type` for reporting, and flow start time is retained as `__time` for chronological cross-validation. Prepared CSVs are written to `data_split/Raw_DATASET/{train,validation,test}/`.

## Model training and evaluation

The model compares three LightGBM configurations using five expanding-window chronological folds on the training split. It selects the configuration with the highest mean balanced accuracy, then fits the final model on train plus validation data. The later test split is evaluated once. The model uses class weights to account for class imbalance.

The test metrics include accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, PR-AUC, false-positive rate, false-negative rate, and a confusion matrix. The matrix is printed in the terminal and stored in `model_results/Raw_DATASET/metrics.json` under `test_confusion_matrix_labels_0_1`. The fitted model is saved as `model_results/Raw_DATASET/lightgbm_model.joblib`.

## Run

From PowerShell in the project directory, with the virtual environment active:

```powershell
python main.py
```

Or run the virtual environment's interpreter directly:

```powershell
.venv/Scripts/python.exe -B main.py
```
