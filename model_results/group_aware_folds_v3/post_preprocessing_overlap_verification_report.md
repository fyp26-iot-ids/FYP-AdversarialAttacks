# Final-pass transformed-vector overlap verification

| Fold | Matching vectors | Validation rows affected | Normal affected (%) | Attack affected (%) | Conflicting-label vectors |
|---|---:|---:|---:|---:|---:|
| 1 | 5 | 5 | 0 (0.000000000%) | 5 (0.000160217%) | 0 |
| 2 | 0 | 0 | 0 (0.000000000%) | 0 (0.000000000%) | 0 |
| 3 | 1 | 1 | 0 (0.000000000%) | 1 (0.000032043%) | 0 |
| 4 | 0 | 0 | 0 (0.000000000%) | 0 (0.000000000%) | 0 |
| 5 | 0 | 0 | 0 (0.000000000%) | 0 (0.000000000%) | 0 |

Each preprocessor was fitted on its training complement only. Unchanged order: training-median imputation, fixed log1p on ten non-port numerical predictors, training StandardScaler, training categorical mappings (missing 0, unknown 1), unchanged Boolean codes, float32 conversion. Ports are scaled but not logged.

Equality compares complete 92-byte vectors of all 23 finite float32 predictors, with signed zero normalized. Hashes only route records; full-key sorting and comparison prove equality. Unique clean catalog keys are transformed in bounded chunks, and original class multiplicities recover exact row counts. Training and validation matrices are never simultaneously loaded into RAM.

Zero overlap: False. Remaining fold-specific occurrences: 6. Every remaining occurrence crosses newly distinct global components and therefore represents a relationship not covered by the accumulated constraints. New exact keys, group IDs and class counts are recorded in new_collisions.json and per-fold matching_vectors.jsonl. No additional merging or fitting was performed after these results.

The pre-imputation groups remain disjoint; any remaining equality is introduced by preprocessing/precision. This verification does not independently decompose each new collision by transformation stage. Final-test overlap is not assessed.

If overlap remains, retain v3 as an explicitly non-zero-overlap candidate and seek review of the evaluation policy; do not claim unseen-exact-vector evaluation or negligible score impact. The final authorized correction attempt has ended.