"""Score the existing LightGBM model on the saved test files in small batches."""
from pathlib import Path
import hashlib
import json
import sys
import joblib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/'model_results'/'Raw_DATASET'/'lightgbm_model.joblib'
TEST=ROOT/'data_split'/'Raw_DATASET'/'test'
OUTPUT=ROOT/'falsification_luqman'/'results'/'Raw_DATASET'/'existing_model_verification.json'

def inventory(paths):
    return [{'name':p.name,'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in paths]

def main():
    paths=sorted(TEST.glob('*.csv'))
    if not paths: raise FileNotFoundError(f'No test CSV files found in {TEST}')
    if not MODEL.is_file(): raise FileNotFoundError(f'Model not found: {MODEL}')
    model_hash=hashlib.sha256(MODEL.read_bytes()).hexdigest()
    model=joblib.load(MODEL); features=list(model.feature_name_)
    before=inventory(paths); matrix=np.zeros((2,2),dtype=np.int64)
    for path in paths:
        count=0
        for chunk in pd.read_csv(path,usecols=features+['label'],dtype={**{f:'float32' for f in features},'label':'int8'},chunksize=20000):
            values=chunk[features]
            if not np.isfinite(values.to_numpy()).all() or not chunk['label'].isin([0,1]).all():
                raise ValueError(f'Invalid feature values or labels in {path.name}')
            pred=(model.predict_proba(values,num_threads=2)[:,1]>=.5).astype('int8')
            matrix += np.bincount(chunk['label'].to_numpy()*2+pred,minlength=4).reshape(2,2)
            count+=len(chunk)
        print(f'Scored {path.name}: {count:,} rows',flush=True)
    if before!=inventory(paths) or model_hash!=hashlib.sha256(MODEL.read_bytes()).hexdigest():
        raise RuntimeError('Test files or model changed during scoring; no report saved.')
    n=int(matrix.sum())
    report={'model_sha256':model_hash,'test_files':before,'test_rows':n,'threshold':.5,
            'confusion_matrix_labels_0_1':matrix.tolist(),'accuracy':float(np.trace(matrix)/n),
            'true_negative':int(matrix[0,0]),'false_positive':int(matrix[0,1]),
            'false_negative':int(matrix[1,0]),'true_positive':int(matrix[1,1]),
            'note':'Scored existing saved model only; this does not retrain or evaluate PGD.'}
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    OUTPUT.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__': main()
