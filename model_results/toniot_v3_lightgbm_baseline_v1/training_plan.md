# Revised TON_IoT v3 baseline runner plan

PREPARED ONLY. No pilot, Dataset construction, training or model prediction is authorized by this update. Configuration, all historical parameters, dataset/cache, labels, v3 assignment and saved preprocessing remain unchanged. The prior runner/plan/launcher/status are backed up under revisions/.

## Fixed experiment and data flow

Use all 16,000,376 development-cache rows from full_fold_preparation_v1/clean_storage.npy and labels.npy, aligned with group_aware_folds_v3/fold_assignments.npy. Fold k trains on assignment != k and predicts assignment == k. Source row identity is the cache row index; the existing v1 source-row mapping remains the provenance reference. No final-test or outer-validation data is opened. The input manifest pins paths, SHA-256, sizes and mtimes. Package versions, saved preprocessor state and assignment identity are checked. No fitting or partial fitting of preprocessing occurs.

Training is chunk-transformed (20,000 rows) through the exact saved fold preprocessor into a disk float32 matrix. Same 23 predictors, numeric/category/Boolean processing, float32 values, balanced training-only class weights, seed 42 and all historical parameters. The native Dataset/Sequence interface and 300 boosting rounds remain as previously documented; numeric category codes remain numerical. Sequence reads at most 4,096 rows and widens saved float32 to float64 losslessly for the sampling interface. No sample reduction, bin-count change, thread cap or hyperparameter adjustment. Attack=1, prediction >=0.5.

## Transaction and resume protocol

Each attempt has a unique attempts/fold_K_UUID directory. Model, metrics, confusion matrix and predictions are written with .tmp names. Files are closed, and validation checks saved model feature names/iteration range, prediction shape/dtype, strictly increasing row IDs, exact fold membership and labels, finite probabilities, class counts, confusion matrix and derived metrics. Exact AUC is computed directly from the temporary predictions before validation. The model is released before reopening it for structural validation.

After validation, each file is fsynced and atomically renamed within the attempt. Nothing is a completed fold yet. The worker rechecks input hashes and emits ready.json. Only after a successful monitored worker exit does the supervisor hash every required artifact and write completion.json atomically. The manifest includes fold ID, configuration-file hash, assignment hash, runner/support-code hashes, file sizes and SHA-256 values. The whole attempt directory is then renamed to fold_K on the same drive. Completion is defined by a valid manifest, not the mere existence of a file or status message.

On restart, the OS supervisor lock is acquired first. Completed folds are reused only if all manifest identities and artifact hashes validate. A sealed attempt interrupted before directory promotion can be promoted without retraining. An unsealed attempt is archived intact and rerun. Invalid committed folds are renamed into archive/ with a reason before a new attempt; no existing fold directory is replaced. Valid completed folds are skipped without rewriting their files. Configuration/code changes invalidate compatibility; old results are backed up with the mismatch reason rather than mixed into a new aggregate. Old live workers prevent recovery.

Prediction output is one structured predictions.npy per fold: original cache row index (int64), Attack probability (float64), and true label (int8). Five immutable fold files plus the final OOF index are the memory-efficient OOF equivalent. There is no shared writable global OOF matrix. Strictly increasing fold-specific IDs and exact expected cardinalities establish once-only coverage. Aggregate output is in runs/RUN_ID, never overwritten by a later run.

fsync and same-volume atomic rename protect against ordinary process interruption. They cannot guarantee survival of power loss, filesystem corruption or hardware failure; hashes detect subsequent damage. No guarantee of uninterrupted execution or unconditional recovery is claimed. A partial, unsealed fold may need full retraining, but verified completed folds do not.

## Memory by stage

- Loading/preprocessing: raw float64 chunk ~3.51 MiB plus bounded pandas/numeric/transformed copies. Fold IDs and labels are memory mapped. No full dense matrix is concatenated into RAM.
- Training scratch: largest complement 12,800,301 x 23 float32 values = 1,177,627,692 bytes (~1.097 GiB) on disk. Labels ~12.2 MiB; full training weights ~48.8 MiB. LightGBM may retain/copy these arrays internally. Sequence's 200,000-row bin sample has 35.1 MiB float64 payload plus sampling overhead.
- Native fitting: compressed features, row indices, gradients/Hessians, bags and per-thread workspaces remain in RAM. Illustrative bins ~281 MiB and two double vectors ~195 MiB are not upper bounds. No claim that full fitting fits 1,000 MiB until measured. Native Dataset construction and fitting remain the main bottleneck.
- Prediction: validation is transformed and predicted in 20,000-row source chunks; scores go to a fold-local structured memory map (~51.9 MiB for 3.2M rows). The model and Dataset are released before metric calculation.
- Metrics: confusion-derived metrics use constant-size counts. Exact ROC-AUC and average precision use SQLite disk storage and an exact descending float64 score index, grouping equal scores. ROC uses integer pair counts with half credit for ties; AP uses grouped precision increments with compensated summation. No binning, approximation, trapezoidal PR substitution or metric change. SQLite cache is 8 MiB, mmap disabled, temp_store=FILE, sort scratch explicitly directed into the attempt directory. SQLite still has native buffers; the monitor applies during this stage too. Synthetic tied-score and multi-chunk tests compare against sklearn. Last-bit floating-point differences are possible.

Expected active scratch remains a few GiB (matrix, labels, ~52 MiB predictions, SQLite table/index/sort scratch, model and logs), with a mandatory 20 GiB free reserve. This is an estimate, not a measured ceiling. Interrupted attempts are preserved, so repeated failures consume additional disk; free-space checks stop safely rather than delete evidence automatically.

## Resource and lifecycle safeguards

Startup and each fold require >=2,000 MiB available RAM; runtime requires >=800 MiB available and >=20 GiB free disk. Worker RSS is sampled every 0.5 seconds; Windows peak working-set counters are also recorded and trigger stopping when observed above 1,000 MiB. Parent RSS, available RAM, free disk and attempt size are logged. The 1,000 MiB threshold is a monitored stop condition, NOT a hard OS allocation limit. A fast allocation can exceed it before detection; OOM prevention cannot be guaranteed. Logs report observed peaks, not guaranteed true maxima. No automatic retries or resource-limit relaxation.

An OS-held Windows byte lock prevents concurrent supervisors and is released by process death. The persistent lock file is never deleted to reclaim ownership. PID plus process creation time distinguishes stale metadata from PID reuse. Ambiguous/live ownership fails closed. Old ownership/status and each run's logs are retained. A worker cannot start data work until the supervisor admits it after Windows Job Object assignment. KILL_ON_JOB_CLOSE ensures an admitted worker is terminated if the supervisor disappears. Assignment failure stops before admission. A startup parent check/watchdog covers the pre-admission interval. Job Objects are used for lifecycle only, not memory limits.

Caught failures write stopped status; abrupt kill/power loss cannot execute a final status write. The read-only `runner.py --status` command reconciles persisted status with supervisor PID/creation time and reports abandoned or unknown when appropriate. A subsequent authorized run recovers under the OS lock. To request a cooperative stop, create STOP_REQUESTED in the experiment directory; no subsequent run proceeds while it remains. The supervisor checks it during worker monitoring; chunk/iteration checks also enforce it. Preflight hashing may finish before noticing a stop.

Launcher logs are unique under launches/RUN_ID; it reports early process exit and waits for a supervisor status acknowledgment. Acceptance/preflight does not mean training succeeded. Ongoing status is status.json, attempts/.../status.json, per-attempt resources.csv and stdout/stderr.log; after commit these move to fold_K/. Resource summaries and manifests remain in completed folds. No recurring chat polling is required.

Windows lifecycle reference: https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects

## Future controlled pilot (NOT executed)

The smallest faithful resource pilot is ONE full fold, initially fold 1, using all its rows and all 300 historical rounds, followed by its complete validation prediction and exact metrics. It is small in number of folds, not a sampled dataset or reduced-round approximation. Dataset construction alone cannot certify training/metric peak memory. The pilot stops after that one fold, with state pilot_complete_awaiting_review; it never automatically launches folds 2-5. A successful pilot fold is transactionally committed and can be reused by a later separately authorized full run.

Future background command in PowerShell, only after authorization:

```powershell
& 'D:\FYP-AdversarialAttacks\model_results\toniot_v3_lightgbm_baseline_v1\launch_background.ps1' -StartTraining -Mode Pilot -Fold 1
```

Read-only progress command:

```powershell
& 'D:\FYP-AdversarialAttacks\.venv\Scripts\python.exe' -B 'D:\FYP-AdversarialAttacks\model_results\toniot_v3_lightgbm_baseline_v1\runner.py' --status
```

Before considering the other four folds, review pilot resources.csv/resources.json, all stage timings, minimum RAM/free disk, observed peak worker memory, scratch size, completion hashes and any safeguard failure. A breach stops the pilot; do not silently reduce rows, change parameters or raise limits. One successful fold does not prove all folds fit; each remains individually guarded. Failed/incomplete attempts are retained for diagnosis. Full execution later requires -Mode Run and is not authorized here.

## Evaluation limitations

Six verified preprocessing-induced overlap occurrences remain: five in fold 1 and one in fold 3, affecting six Attack validation rows, zero Normal rows and no conflicting-label vectors. This is not zero-overlap evaluation; do not assume negligible score impact. Historical metrics used a different evaluation protocol and are not directly comparable. All original dataset/v3/preprocessing/configuration artifacts remain untouched. No final-test access, oversampling, adversarial examples, commits or pushes.
