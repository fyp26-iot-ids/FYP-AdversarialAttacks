"""Check that saved test metrics belong to the model and current test split."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def verified_baseline():
    model=ROOT/'model_results'/'Raw_DATASET'/'lightgbm_model.joblib'
    digest=hashlib.sha256(model.read_bytes()).hexdigest()
    files=sorted((ROOT/'data_split'/'Raw_DATASET'/'test').glob('*.csv'))
    if not files:raise FileNotFoundError('No prepared test CSV files found')
    info=[{'name':p.name,'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in files]
    paths=[ROOT/'model_results'/'Raw_DATASET'/'metrics.json',ROOT/'falsification_luqman'/'results'/'Raw_DATASET'/'existing_model_verification.json']
    for path in paths:
        if not path.is_file():continue
        report=json.loads(path.read_text(encoding='utf-8'))
        test_files=[{'name':x['name'],'size':x.get('size',x.get('bytes')),'mtime_ns':x['mtime_ns']} for x in report.get('test_files',[])]
        if report.get('model_sha256')!=digest or test_files!=info:continue
        matrix=np.asarray(report.get('test_confusion_matrix_labels_0_1',report.get('confusion_matrix_labels_0_1')),dtype=np.int64)
        rows=report.get('final_test_rows',report.get('test_rows'))
        if matrix.shape==(2,2) and not (matrix<0).any() and int(matrix.sum())==rows and rows>0:
            return matrix,path
    raise ValueError('Current model and test files have no matching baseline report. Run falsification_luqman/verify_existing_model.py first.')
