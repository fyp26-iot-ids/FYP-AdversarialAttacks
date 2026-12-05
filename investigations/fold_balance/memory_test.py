"""Small training-only resampling feasibility test; never trains a classifier."""
from pathlib import Path
import sys, json, time, tempfile, hashlib, subprocess, threading, math
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import psutil
from pre_processing.preprocess_shared import SharedPreprocessor
from pre_processing.preprocess import FEATURE_COLUMNS, CATEGORICAL_COLUMNS, BOOLEAN_COLUMNS, clean_features
OUT=ROOT/'model_results/fold_balance_investigation'

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def worker(method):
    from imblearn.over_sampling import RandomOverSampler, SMOTENC
    from sklearn.utils.class_weight import compute_class_weight
    p=psutil.Process(); peak=[p.memory_info().rss]; stop=threading.Event()
    def monitor():
        while not stop.wait(.01):peak[0]=max(peak[0],p.memory_info().rss)
    thread=threading.Thread(target=monitor);thread.start()
    X=pd.read_pickle(OUT/'sample_X.pkl'); y=np.load(OUT/'sample_y.npy')
    base=p.memory_info().rss; start=time.perf_counter()
    attack=int((y==1).sum()); target=math.ceil(2*attack/3)
    categories=CATEGORICAL_COLUMNS+BOOLEAN_COLUMNS
    if method=='A':
        weights=compute_class_weight('balanced',classes=np.array([0,1]),y=y)
        result=X; labels=y
    else:
        sampler=(RandomOverSampler(sampling_strategy={0:target},random_state=42) if method=='B' else
                 SMOTENC(categorical_features=[FEATURE_COLUMNS.index(c) for c in categories],sampling_strategy={0:target},random_state=42,k_neighbors=5))
        result,labels=sampler.fit_resample(X,y)
        assert int((labels==0).sum())==target and int((labels==1).sum())==attack
    assert np.isfinite(result.to_numpy()).all()
    for c in categories:assert set(result[c]).issubset(set(X[c]))
    assert list(result.columns)==FEATURE_COLUMNS and not {'label','type','ts','uid'}&set(result.columns)
    elapsed=time.perf_counter()-start
    peak[0]=max(peak[0],p.memory_info().rss);stop.set();thread.join()
    report=dict(method=method,input_rows=len(X),output_rows=len(result),normal=int((labels==0).sum()),attack=int((labels==1).sum()),seconds=elapsed,rss_before_bytes=base,peak_sampled_rss_bytes=peak[0],peak_increase_bytes=max(0,peak[0]-base),input_dataframe_bytes=int(X.memory_usage(deep=True).sum()),output_dataframe_bytes=int(result.memory_usage(deep=True).sum()),checks='finite values, feature order, excluded targets, categorical domains, ratio for B/C passed')
    (OUT/f'{method}.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)

def main():
    if OUT.exists():raise FileExistsError(OUT)
    OUT.mkdir(parents=True)
    protected=[ROOT/'pre_processing/preprocess.py',ROOT/'pre_processing/preprocess_shared.py',ROOT/'Model/pipeline.py',ROOT/'main.py',ROOT/'model_results/Raw_DATASET/metrics.json',ROOT/'model_results/Raw_DATASET/lightgbm_model.joblib']
    hashes={str(p.relative_to(ROOT)):digest(p) for p in protected}
    rawmeta={str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in (ROOT/'Raw_DATASET').glob('*.csv')}
    rng=np.random.default_rng(42); frames=[]; ids=[]; started=time.perf_counter()
    for i in range(1,17):
        path=ROOT/f'Raw_DATASET/Network_dataset_{i}.csv'
        chosen=np.sort(rng.choice(1000000,1000,replace=False)); offset=0
        for chunk in pd.read_csv(path,usecols=FEATURE_COLUMNS+['label','type','ts'],dtype='string',na_filter=False,chunksize=100000):
            local=chosen[(chosen>=offset)&(chosen<offset+len(chunk))]-offset
            if len(local):
                frames.append(chunk.iloc[local]);ids.extend((path.name,int(v+offset)) for v in local)
            offset+=len(chunk)
        assert offset==1000000
        print(f'Sampled {path.name}',flush=True)
    sample=pd.concat(frames,ignore_index=True);assert len(sample)==16000
    pd.DataFrame(ids,columns=['source_file','source_row_zero_based']).to_csv(OUT/'sample_ids.csv',index=False)
    with tempfile.TemporaryDirectory() as temp:
        work=Path(temp);path=work/'sample.csv';sample.to_csv(path,index=False)
        processor=SharedPreprocessor();processor.fit([path],work)
        X=processor.transform(clean_features(sample));X.to_pickle(OUT/'sample_X.pkl')
        np.save(OUT/'sample_y.npy',sample.label.astype('int8').to_numpy())
    for method in 'ABC':
        subprocess.run([sys.executable,'-B',str(Path(__file__)),method],check=True,cwd=ROOT)
    assert hashes=={str(p.relative_to(ROOT)):digest(p) for p in protected}
    assert rawmeta=={str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in (ROOT/'Raw_DATASET').glob('*.csv')}
    (OUT/'provenance.json').write_text(json.dumps(dict(seed=42,sample_rows=16000,sampling='1000 uniformly sampled row IDs per one-million-row source file 1-16; excludes 376 boundary training rows from file 17; no validation/test read',feature_order=FEATURE_COLUMNS,protected_sha256=hashes,raw_size_mtime_unchanged=True,total_seconds=time.perf_counter()-started,python=sys.version),indent=2))
if __name__=='__main__':
    if len(sys.argv)>1:worker(sys.argv[1])
    else:main()
