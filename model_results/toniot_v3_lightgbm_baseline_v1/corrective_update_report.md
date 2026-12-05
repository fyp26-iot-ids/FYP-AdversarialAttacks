# Corrective runner update review

Prepared only: no pilot, LightGBM Dataset construction, training or model prediction performed. The experiment configuration and historical parameters are unchanged; no raw data, v3 artifact, saved preprocessor or final-test data was modified or evaluated.

Changes:
- Per-fold temporary model/metrics/confusion/prediction files, semantic validation, fsync and atomic file rename. A hash/identity completion manifest is written only after successful monitored worker exit; directory promotion is the fold commit.
- Restart validates configuration, assignment and runner identities plus every required artifact's hash. Valid folds are skipped. Invalid or incomplete outputs are archived intact with reasons. Sealed attempts interrupted before promotion can be recovered without retraining. No shared writable OOF file.
- Disk-indexed exact ROC-AUC and average precision replace full validation sorting arrays. Equal float64 scores are grouped, with no approximation or PR metric change. Training datasets are detached from the Booster before prediction; the model is released before metrics. SQLite sort scratch remains on the monitored drive.
- OS-held supervisor lock, PID creation-time checks, Windows kill-on-close Job Object, worker admission gate and startup parent watchdog. Unique run/launch logs, conservative stale-owner handling, and read-only --status liveness reconciliation.
- One-fold pilot mode stops for review. It uses the full training complement and unchanged 300 rounds, not sampled data or altered hyperparameters. A later authorized full run can reuse its verified results.

Validation: 20 synthetic tests passed during preparation. Coverage includes successful Windows flush/finalization, interrupted JSON/manifest writes, incomplete outputs, artifact/configuration/assignment mismatch, overwrite refusal, archival preservation, sealed-attempt recovery, supervisor resume/skip and invalid-fold retry, active/stale/PID-reused locks, abrupt supervisor death, Windows worker cleanup, abandoned-status detection, and exact AUC/AP equivalence to sklearn with ties and multiple insertion chunks. Initial sandbox execution could not access test temporary directories; tests passed outside the sandbox. Dummy subprocesses only; no project training was launched. Installed-file test and preflight results are recorded separately.

Remaining risks and limits:
- Full native fitting under 1,000 MiB is NOT proven. The threshold is a monitored stop condition (0.5-second sampling and observed Windows working-set peak), not an OS memory allocation cap. Rapid spikes/OOM remain possible.
- Power loss or forced termination may prevent a final status write. --status detects absent/reused owners; restart validates hashes. Atomic rename/fsync is not a hardware or filesystem corruption guarantee.
- A successful one-fold pilot measures only that fold. Later folds remain guarded and may fail. No automatic retries after a memory failure.
- Unsealed attempts require retraining; valid completed folds are preserved. Archived attempts consume disk and are not silently deleted.
- Real LightGBM fitting, model serialization and full-data SQLite resource peaks have not been exercised in these synthetic tests. The authorized pilot is needed to measure them.
- Six residual preprocessing-induced overlap occurrences remain (fold 1: five; fold 3: one), all Attack rows, with no conflicting labels. Evaluation is not zero-overlap.

Future pilot command (NOT executed):

```powershell
& 'D:\FYP-AdversarialAttacks\model_results\toniot_v3_lightgbm_baseline_v1\launch_background.ps1' -StartTraining -Mode Pilot -Fold 1
```

Monitor status.json, launches/RUN_ID/stderr.log, and attempts/fold_1_UUID/status.json/resources.csv. On successful commit the attempt becomes fold_1/. The machine must remain awake; no open chat or recurring assistant polling is required.

No unconditional memory, power-loss durability or immediate status-update guarantee can safely be made. These limits are explicit; the runner stops rather than changing the experiment.


## Historical pilot failure summaries retained before approved log cleanup (2026-12-01)

These are retrospective outcomes, separate from the preparation-only validation described above. No fold completed in these three pilots.

- Launch 1fac8d611f4c4842949224a82a8f7e20; attempt fold_1_c202fea7cb24401e929709bfcf081c0f (now archived with suffix a6f49c245f3a48a99f30cda818d43dce): training stopped when the worker callback measured RSS 1,350.9 MiB, above the 1,000 MiB stop threshold. Available system RAM was 1,207.1 MiB, above the 800 MiB runtime minimum. The supervisor incorrectly monitored the Python launcher, so its roughly 4 MiB resource measurement is not the actual training interpreter's peak. The launcher reported worker exit 1.
- Launch a2f6187a35134ec29cb81c51edbc5879; attempt fold_1_5412f78cf8664c2bb93a907b1b15472b (now archived with suffix 5438f3c9aac3467698bdc7112e201c27): startup verification refused to proceed because available RAM was 1,968.2 MiB, below the 2,000 MiB startup minimum. Worker RSS was 141.3 MiB. Training did not begin; the launcher reported worker exit 1.
- Launch dde9215c6df44050a4fe1f78c5a03aa5; attempt fold_1_a85d152d83f74024bdd7cd398f012837: the corrected monitor detected the actual training interpreter at RSS 1,152.2 MiB (recorded peak 1,152.171875 MiB), above the 1,000 MiB threshold. Available RAM was 1,897.3 MiB. Termination produced exit code 15. A secondary cleanup check reported 'Launcher exited with live process-tree members', masking the memory-stop reason in the top-level status. The attempt resources.json retains the primary memory-stop explanation. Empty worker stdout/stderr do not imply success.

Approved cleanup removes only the stdout.log and stderr.log pairs from these three attempt/archive directories and three launch directories. Status files, resource measurements, stage histories, identity records, and other evidence remain preserved. Earlier approved cleanup removed only regenerable scratch matrices and labels. Monitoring and shutdown-reporting corrections were subsequently tested synthetically; these historical outcomes do not establish full-fold memory feasibility. No thresholds or experiment settings are changed by this summary.