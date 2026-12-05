"""Fold-local preprocessing adapter. No resampling or model training on import."""
from pathlib import Path
import sys,tempfile,json
import numpy as np
import pandas as pd
import joblib
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from pre_processing.preprocess_shared import SharedPreprocessor, LOG_COLUMNS
from pre_processing.preprocess import FEATURE_COLUMNS,NUMERICAL_COLUMNS,clean_features,validate_targets

def fit_fold(raw_train, artifact_dir, max_rows=50000):
    """Fit a fresh processor using ONLY caller-selected raw fold-training rows.

    Bounded-memory development entry point; explicitly refuses large input.
    Caller must enforce disjoint raw identities and chronological boundaries.
    """
    if not 0<len(raw_train)<=max_rows:raise ValueError('Empty or oversized fold; full-scale execution requires a separate reviewed path')
    validate_targets(raw_train)
    artifact_dir=Path(artifact_dir)
    if artifact_dir.exists():raise FileExistsError(artifact_dir)
    artifact_dir.mkdir(parents=True)
    processor=SharedPreprocessor()
    with tempfile.TemporaryDirectory(dir=artifact_dir) as name:
        work=Path(name); path=work/'fold_train.csv'
        raw_train[FEATURE_COLUMNS+['label','type','ts']].to_csv(path,index=False)
        processor.fit([path],work)
    joblib.dump(processor,artifact_dir/'preprocessor.joblib')
    config=dict(feature_order=FEATURE_COLUMNS,numeric_columns=NUMERICAL_COLUMNS,log_columns=LOG_COLUMNS,training_rows=len(raw_train),medians=processor.medians.tolist(),category_mappings=processor.mappings,scaler_mean=processor.scaler.mean_.tolist(),scaler_scale=processor.scaler.scale_.tolist(),scaler_variance=processor.scaler.var_.tolist(),scaler_n_samples_seen=int(processor.scaler.n_samples_seen_),missing_category_code=0,unknown_category_code=1)
    (artifact_dir/'config.json').write_text(json.dumps(config,indent=2))
    return processor

def transform_only(processor,raw):
    # No fit call, target inference, or learned statistics on held-out data.
    return processor.transform(clean_features(raw))
