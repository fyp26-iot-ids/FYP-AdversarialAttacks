# Baseline metadata reconciliation — read-only

## Finding

**Dataset identity is established with high confidence as the processed Network TON_IoT (ToN_IoT) collection from UNSW Canberra. The NF-UNSW-NB15 display name in the historical metrics is incorrect.** This conclusion combines download-origin metadata, exact header structure, published schema, existing full-population statistics, model feature names and code dispatch. It is not inferred from filenames alone.

The current model and metrics are consistent with the historical TON_IoT chronological experiment. They are not results from v3. The saved hyperparameters are suitable as the fixed historical configuration for a new v3 baseline; they are not newly tuned or validated for v3. No model was trained, evaluated, predicted with, or refitted in this investigation.

## Dataset identity evidence

The official [UNSW TON_IoT page](https://research.unsw.edu.au/projects/toniot-datasets) describes Zeek-derived network data and links its distribution to the SharePoint account `z5025758_ad_unsw_edu_au`. Windows Zone.Identifier streams on the local CSVs point to that same account. For example, file 1 records download UniqueId `e1622bb1-117c-49ea-b0ab-ffdc59ffbcc6`; file 6 records `3346bcf1-0029-4c21-add4-e9787693fdce`. The last file records an Office CSV export and a referrer to that UNSW account. See evidence.json for all 23 headers and sanitized download origins.

All 23 files were inspected at header level: 22 have the expected 46 columns; file 6 additionally has `uid`. Excluding that identifier, their full ordered headers agree. This review did not rescan 22 million raw rows. The prior complete scan in `model_results/seasonality_balance_audit/audit.md` reports 22,339,021 rows and 796,380 Normal rows. These equal Table 8 of the [dataset author’s paper](https://www.researchgate.net/publication/352055999_A_new_distributed_architecture_for_evaluating_AI-based_security_systems_at_the_edge_Network_TON_IoT_datasets). Its Tables 1–7 describe the same 44 input attributes and two targets.

The official download folder currently redirects to sign-in in the browser tool. The author-uploaded paper, linked by UNSW, was accessible. No publisher checksum or original download receipt was found among the inspected project artifacts. Zone metadata is mutable and is supporting evidence, not a cryptographic signature. Identity is established; byte-for-byte equivalence of every local CSV to a particular publisher release is not certified.

## Feature-schema comparison

All 23 v3 predictors occur in the author’s schema; the following table gives their published IDs and the project representation. Feature spelling and ordering were checked against local raw headers, preprocessing code, the saved model and all five v3 configurations. Table references are to the [author’s paper](https://www.researchgate.net/publication/352055999_A_new_distributed_architecture_for_evaluating_AI-based_security_systems_at_the_edge_Network_TON_IoT_datasets).

| v3 predictor | Published ID | Project handling |
|---|---:|---|
| src_port | 3 | Numerical: training median, scaling (no log) |
| dst_port | 5 | Numerical: training median, scaling (no log) |
| proto | 6 | Training category mapping; missing 0, unknown 1 |
| service | 7 | Training category mapping; missing 0, unknown 1 |
| duration | 8 | Numerical: training median, scaling, log1p |
| src_bytes | 9 | Numerical: training median, scaling, log1p |
| dst_bytes | 10 | Numerical: training median, scaling, log1p |
| conn_state | 11 | Training category mapping; missing 0, unknown 1 |
| missed_bytes | 12 | Numerical: training median, scaling, log1p |
| src_pkts | 13 | Numerical: training median, scaling, log1p |
| src_ip_bytes | 14 | Numerical: training median, scaling, log1p |
| dst_pkts | 15 | Numerical: training median, scaling, log1p |
| dst_ip_bytes | 16 | Numerical: training median, scaling, log1p |
| dns_qclass | 18 | Training category mapping; missing 0, unknown 1 |
| dns_qtype | 19 | Training category mapping; missing 0, unknown 1 |
| dns_rcode | 20 | Training category mapping; missing 0, unknown 1 |
| dns_AA | 21 | Boolean F=0, T=1, missing=2 |
| dns_RD | 22 | Boolean F=0, T=1, missing=2 |
| dns_RA | 23 | Boolean F=0, T=1, missing=2 |
| dns_rejected | 24 | Boolean F=0, T=1, missing=2 |
| http_request_body_len | 36 | Numerical: training median, scaling, log1p |
| http_response_body_len | 37 | Numerical: training median, scaling, log1p |
| http_status_code | 38 | Training category mapping; missing 0, unknown 1 |

The 23-predictor subset and encodings are project choices, not the publisher’s complete input schema. DNS class/type/rcode and HTTP status are treated as categories by this project even though the paper lists numeric storage types. All final inputs are float32. Timestamp, IPs, uid, free-text fields and targets are excluded. The paper recommends excluding ports for new evaluations; the reviewed v3 retains ports. Record that design limitation, but do not silently alter the locked features.

## Why the name became wrong

`pre_processing/preprocess_shared.py:371` dispatches from actual CSV headers: `Label` plus `Attack` selects the NF handler; `ts` plus `label` plus `type` selects the Zeek handler. Local headers select Zeek. Independently, `Model/pipeline.py:242` maps the directory Raw_DATASET to the literal display name `Raw_DATASET (NF-UNSW-NB15)`, then passes that name to train_dataset and writes it into metrics.json. The display name does not select the feature schema.

The same hard-coded model name exists in Git commit f2321ec (2026-11-22). The README also assumes an NF CSV, contrary to the actual files. Earlier read-only findings (`fold_balance_investigation/leakage_check_report.md`, `fold_local_preprocessing_smoke/correction_findings.md`, and `investigations/fold_local_baseline/README.md`) explicitly recorded this naming error. No historical metadata or README was edited here.

## Artifact and experiment lineage

| Artifact | Experiment / interpretation |
|---|---|
| Raw_DATASET/Network_dataset CSVs | Local processed TON_IoT network collection; headers and download origins inspected |
| model_results/Raw_DATASET/lightgbm_model.joblib | Historical final LightGBM model; exact ordered 23-feature match and all selected parameters match metrics.json |
| model_results/Raw_DATASET/metrics.json | Historical expanding-window CV selection, followed by train plus outer-validation fitting and a historical test evaluation; erroneous dataset display name |
| full_fold_preparation_v1/reconstruction.json and clean_storage.npy | Reconstructed development-training population, 16,000,376 rows; original row/source mapping and reversible category storage |
| full_fold_preparation_v1/fold_* | Later fold-local preprocessing preparation on reconstructed chronological folds; no model results |
| group_aware_folds_v1 | Original clean-group assignment on that development cache |
| group_aware_folds_v2 | Five bounded transformed-collision correction iterations; no model training |
| group_aware_folds_v3 | One final correction of v2 iteration 5; 505 supergroups, 1,015 implicated clean groups, 11 moved rows; no trained baseline yet |
| v3/post_preprocessing_overlap/fold_* | Saved preprocessors fitted on each v3 training complement; configuration, model-input precision and assignment SHA verified |

The historical metrics record 16,000,376 training, 2,999,650 added outer-validation, and 3,338,995 test rows: total 22,339,021, matching the prior complete raw audit. This is supporting accounting evidence; the saved model alone does not prove its exact training row identities. Historical source features/parameter agreement and hash continuity support the label-error explanation rather than a different-dataset metrics file.

The original final-fit preprocessing object and immutable run-time manifest are absent from the historical baseline folder. Therefore exact historical preprocessing state, row membership and numerical scores cannot be independently certified without re-evaluation, which is prohibited here. Existing reconstruction documents the same limitation. The historical CV also fitted preprocessing before its CV split, so its CV scores are not a controlled fold-local reference. Neither historical CV nor test scores should be reused as v3 scores.

Current model and metrics SHA-256 match the values recorded in the earlier fold-balance provenance audit. All hashes and per-fold preprocessor fingerprints are in evidence.json. v3 group_fold and fold_assignments match their saved validation hashes. The six residual vector occurrences remain documented (fold counts 5,0,1,0,0); no zero-overlap claim is made.

## Configuration suitability and intended use

The prior `full_fold_preparation_v1/execution_plan.md` explicitly locks baseline A to the historical best_parameters and balanced class weights. `investigations/fold_local_baseline/README.md` likewise requires retaining the historical parameters and threshold 0.5. This establishes the intended configuration for the ongoing controlled baseline work. The new v3 split changes evaluation membership, not the chosen model specification.

Selected parameters, matching the saved model:

```json
{
  "objective": "binary",
  "n_estimators": 300,
  "learning_rate": 0.05,
  "class_weight": "balanced",
  "random_state": 42,
  "n_jobs": -1,
  "verbosity": -1,
  "subsample_freq": 1,
  "num_leaves": 31,
  "max_depth": 7,
  "min_child_samples": 100,
  "subsample": 0.8,
  "colsample_bytree": 0.8,
  "reg_lambda": 2.0
}
```

Additional saved defaults include gbdt boosting, min_child_weight=0.001, min_split_gain=0, reg_alpha=0, subsample_for_bin=200000. Use Attack=1, threshold >=0.5, precision with Attack positive and PR-AUC defined as average_precision_score, as in historical metric_values; add Normal recall and macro F1 for the requested new evaluation. No hyperparameter search or test-driven selection is required.

## Exact recommended next step

The dataset-name discrepancy is resolved at the available evidence level. On a subsequent training task, create a new experiment named for TON_IoT and group-aware v3; preserve the incorrect historical display label as an explicitly documented provenance fact. Reuse the verified saved v3 preprocessors and assignment, and initialize fresh LightGBM models with the full historical parameter set. Do not reuse the fitted historical model, append outer validation, or open final-test data.

Before launching, prepare and disclose a bounded-memory loading/training design, verify current RAM/disk and enforce resource limits. The historical loader concatenates the whole dataset and is unsuitable to reuse unchanged on an 8 GB machine. Any proposed thread-count, histogram, binning or training API changes must be documented before training; do not reduce data or alter hyperparameters silently. Run five folds sequentially and save status, resource logs, OOF predictions and aggregate metrics in the new experiment. This report does not demonstrate that full LightGBM training fits the 1,000 MiB process limit used by the audits.

No training is launched by this read-only reconciliation. Stop here.

## Preservation and verification limits

Existing size/mtime checks passed for 471 files. Current model/metrics hashes were compared with prior recorded hashes; v3 assignment hashes and saved preprocessor/configuration consistency were checked. Raw reads were headers plus the first two rows of file 1, and download-origin streams; no new full raw scan, test evaluation, prediction or model fitting occurred. A sandbox-denied listing of data_split/Raw_DATASET was not needed for the conclusion; no prepared test data were read. Only this new investigation directory was written.