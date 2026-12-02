"""Reconstruct training-only preprocessing and verify it against existing splits."""
from pathlib import Path
import hashlib
import json
import os
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "src"))
import joblib
import numpy as np
import pandas as pd
from pre_processing.preprocess import FEATURE_COLUMNS
from pre_processing.preprocess_shared import SharedPreprocessor, clean_checked, read_chunks

RAW=ROOT/'Raw_DATASET'
TRAIN=ROOT/'data_split'/'Raw_DATASET'/'train'
OUTPUT=ROOT/'model_results'/'Raw_DATASET'/'preprocessor.joblib'
MANIFEST=OUTPUT.with_name('preprocessor_reconstruction.json')

def fingerprint(path):
    st=path.stat()
    return {'name':path.name,'bytes':st.st_size,'mtime_ns':st.st_mtime_ns}

def main():
    raw=sorted(RAW.glob('*.csv'), key=lambda p:int(p.stem.rsplit('_',1)[-1]))
    if len(raw)<3: raise ValueError('Expected at least three numbered raw CSVs')
    end=max(1,min(len(raw)-2,int(len(raw)*.7)))
    train=raw[:end]
    expected=[TRAIN/p.name for p in train]
    missing=[str(p) for p in expected if not p.is_file()]
    if missing: raise FileNotFoundError('Missing prepared training files: '+', '.join(missing))
    if OUTPUT.exists() or MANIFEST.exists(): raise FileExistsError('Existing preprocessor artifact or manifest: refusing to overwrite')
    before=[fingerprint(p) for p in train]
    prepared_before=[fingerprint(p) for p in expected]
    print(f'Reconstructing from {len(train)} raw training files; existing splits will not be rewritten.',flush=True)
    processor=SharedPreprocessor()
    with tempfile.TemporaryDirectory(prefix='.reconstruct-work-',dir=ROOT) as work:
        processor.fit(train,Path(work))
    print('Comparing reconstructed features with existing prepared training rows...',flush=True)
    indices=sorted(set([0,len(train)//3,2*len(train)//3,len(train)-2]))
    checks=[]
    for index in indices:
        path=train[index]
        sample=next(read_chunks(path)).head(5000)
        got=processor.transform(clean_checked(sample,path.name)).to_numpy(dtype=np.float64)
        want=pd.read_csv(TRAIN/path.name,nrows=len(sample),usecols=FEATURE_COLUMNS)[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        if got.shape != want.shape or not np.allclose(got,want,rtol=1e-9,atol=1e-9):
            raise ValueError(f'Preprocessor does not match existing split in {path.name}; refusing to save.')
        diff=float(np.max(np.abs(got-want)))
        checks.append({'file':path.name,'rows':len(sample),'max_abs_difference':diff})
        print(f'  {path.name}: {len(sample):,} rows match (max difference {diff:.3g})',flush=True)
    if before != [fingerprint(p) for p in train] or prepared_before != [fingerprint(p) for p in expected]:
        raise RuntimeError('Training files changed during reconstruction; refusing to save.')
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=OUTPUT.parent,suffix='.joblib',delete=False) as f: temp=Path(f.name)
    try:
        joblib.dump(processor,temp)
        digest=hashlib.sha256(temp.read_bytes()).hexdigest()
        metadata={'method':'training-only reconstruction','raw_training_files':before,'prepared_training_files':prepared_before,'sample_checks':checks,'preprocessor_sha256':digest,'limitation':'Sample comparisons do not prove equality for every row.'}
        os.replace(temp,OUTPUT)
        try: MANIFEST.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        except Exception:
            OUTPUT.unlink(missing_ok=True)
            raise
    finally:
        temp.unlink(missing_ok=True)
    print(f'Saved verified-on-samples preprocessing settings: {OUTPUT}',flush=True)

if __name__=='__main__': main()
