from pathlib import Path
import sys,json,time,threading,hashlib
import numpy as np
import pandas as pd
import psutil,joblib
from pipeline import ROOT,fit_fold,transform_only,FEATURE_COLUMNS
from Model.pipeline import chronological_cv
OUT=ROOT/'model_results/fold_local_preprocessing_smoke'
def main():
    if OUT.exists():raise FileExistsError(OUT)
    OUT.mkdir(parents=True)
    protected=[ROOT/'pre_processing/preprocess.py',ROOT/'pre_processing/preprocess_shared.py',ROOT/'Model/pipeline.py',ROOT/'model_results/Raw_DATASET/metrics.json',ROOT/'model_results/Raw_DATASET/lightgbm_model.joblib']
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    rawstats={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in (ROOT/'Raw_DATASET').glob('*.csv')}
    process=psutil.Process();peak=[process.memory_info().rss];stop=threading.Event()
    def monitor():
        while not stop.wait(.02):peak[0]=max(peak[0],process.memory_info().rss)
    thread=threading.Thread(target=monitor,daemon=True);thread.start();start=time.perf_counter()
    ids=pd.read_csv(ROOT/'model_results/fold_balance_investigation/sample_ids.csv')
    frames=[]
    for name,group in ids.groupby('source_file',sort=False):
        wanted=group.source_row_zero_based.to_numpy();offset=0;parts=[]
        for chunk in pd.read_csv(ROOT/'Raw_DATASET'/name,usecols=FEATURE_COLUMNS+['label','type','ts'],dtype='string',na_filter=False,chunksize=100000):
            local=wanted[(wanted>=offset)&(wanted<offset+len(chunk))]-offset
            if len(local):parts.append(chunk.iloc[local])
            offset+=len(chunk)
        frames.extend(parts);print('Recovered '+name,flush=True)
    raw=pd.concat(frames,ignore_index=True);assert len(raw)==len(ids)==16000
    times=pd.to_numeric(raw.ts).to_numpy();labels=raw.label.astype('int8')
    folds=chronological_cv(pd.DataFrame(index=raw.index),labels,times);results=[]
    for i,(train,valid) in enumerate(folds,1):
        assert not set(train)&set(valid);assert times[train].max()<times[valid].min()
        foldstart=time.perf_counter();p=fit_fold(raw.iloc[train],OUT/f'fold_{i}')
        before=joblib.hash(p);X=transform_only(p,raw.iloc[train]);V=transform_only(p,raw.iloc[valid]);assert before==joblib.hash(p)
        assert int(p.scaler.n_samples_seen_)==len(train)
        assert list(X)==list(V)==FEATURE_COLUMNS
        a=ids.iloc[train].copy();a['partition']='train';b=ids.iloc[valid].copy();b['partition']='validation';pd.concat([a,b]).to_csv(OUT/f'fold_{i}/assignments.csv',index=False)
        results.append(dict(fold=i,train_rows=len(train),validation_rows=len(valid),train_classes={str(k):int(v) for k,v in labels.iloc[train].value_counts().items()},validation_classes={str(k):int(v) for k,v in labels.iloc[valid].value_counts().items()},seconds=time.perf_counter()-foldstart,feature_count=len(X.columns),train_fit_only_verified=True))
        print(f'Fold {i} preprocessing checks passed',flush=True)
    stop.set();thread.join()
    assert hashes=={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    assert rawstats=={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in (ROOT/'Raw_DATASET').glob('*.csv')}
    report=dict(sample_rows=len(raw),folds=results,total_seconds=time.perf_counter()-start,peak_sampled_rss_bytes=peak[0],disk_bytes=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()),historical_files_unchanged=True,limitations=['Smoke folds use existing chronological_cv logic on the saved 16k training-only sample; not the original full-data fold assignments.','No model fitted, no resampling, no final validation or test read.','Exact predictor overlap not checked; fold-local preprocessing alone does not certify leakage-free evaluation.','Full-data fold manifests must be reconstructed and verified before A/B.'])
    (OUT/'smoke_results.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
