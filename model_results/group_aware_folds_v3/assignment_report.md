# Final bounded group-aware correction v3

Status: STOPPED: transformed overlap remains; not finalized as zero-overlap. Exactly one additional correction pass was performed. No further correction will run.

Reused v2 iteration 5. Global union retained all 495 previous supergroups and added all 10 remaining pairs (11 fold-specific occurrences), producing 505 supergroups containing 1,015 original clean groups. Transitive closure spans all folds. All other clean groups remain individual assignment units.

Every one of 16,000,376 rows is assigned once. Original group multiplicities, labels and predictors are preserved. All supergroups and all 16 mixed-label clean groups remain intact. 11 rows changed folds, including 1 unaffected singleton balancing moves.

Assignment retains as many rows locally as possible within each component, breaks ties by class load and fold number, and compensates using unaffected same-class singletons. This is not a proven global minimum of row movements.

| Fold | Validation rows | Normal | Attack | Training Normal | Training Attack |
|---|---:|---:|---:|---:|---:|
| 1 | 3200075 | 79314 | 3120761 | 317259 | 12483042 |
| 2 | 3200075 | 79314 | 3120761 | 317259 | 12483042 |
| 3 | 3200075 | 79315 | 3120760 | 317258 | 12483043 |
| 4 | 3200075 | 79315 | 3120760 | 317258 | 12483043 |
| 5 | 3200076 | 79315 | 3120761 | 317258 | 12483042 |

Original class targets were restored exactly. Each class and total fold size has the integer-optimal one-row range. Validation identities changed; grouping remains nonchronological. Any future comparative experiments must share the same reviewed assignment.

Runtime: 56.08 minutes. Startup RAM 2876.0 MiB; free disk 164.93 GiB. Startup minimum 2000 MiB; runtime minimum 800 MiB available, maximum 1000 MiB process RSS, 20 GiB free disk reserve. Per-fold overlap.json records resource measurements.

Historical file size/mtime preservation checks passed (374 files); these are not full cryptographic dataset checks. Previous assignment array hashes were verified. No models, resampling, adversarial examples, final-test modifications, commits or pushes.

Artifacts: fold_assignments.npy, group_fold.npy, supergroups.json, fold_counts.csv, validation_report.json; post_preprocessing_overlap contains each fitted training-only preprocessor, configuration, exact matching-vector records and row counts. Reuse v1 row_group_ids.npy, group catalog and source identity mappings read-only. See the separate overlap verification report. Stop for review.