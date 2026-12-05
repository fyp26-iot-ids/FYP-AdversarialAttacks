"""Disk-backed fold reconstruction and exact vector audit; no model training."""
from pathlib import Path
import sys,json,time,sqlite3,tempfile,hashlib,math,gc,threading
import numpy as np
import pandas as pd
import psutil,joblib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from pre_processing.preprocess import FEATURE_COLUMNS,NUMERICAL_COLUMNS,CATEGORICAL_COLUMNS,BOOLEAN_COLUMNS,clean_features,validate_targets
from pre_processing.preprocess_shared import SharedPreprocessor
OUT=ROOT/'model_results/full_fold_preparation_v1'
CHUNK=10000

def guard():
    if psutil.virtual_memory().available<600*2**20:raise MemoryError('Safety stop: available system RAM below 600 MiB; resume only after review')
    if psutil.Process().memory_info().rss>1000*2**20:raise MemoryError('Safety stop: audit RSS over 1000 MiB')
def dump(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2),encoding='utf-8')
def blocks(n):
    for start in range(0,n,CHUNK):
        guard();yield start,min(start+CHUNK,n)
def reconstruct():
    if OUT.exists():raise FileExistsError(OUT)
    OUT.mkdir(parents=True)
    metrics=json.loads((ROOT/'model_results/Raw_DATASET/metrics.json').read_text())
    n=metrics['train_rows_for_cv']; times=np.lib.format.open_memmap(OUT/'times.npy',mode='w+',dtype='int64',shape=(n,)); labels=np.lib.format.open_memmap(OUT/'labels.npy',mode='w+',dtype='int8',shape=(n,))
    cache=np.lib.format.open_memmap(OUT/'clean_storage.npy',mode='w+',dtype='float64',shape=(n,23))
    source_rows=np.lib.format.open_memmap(OUT/'raw_row_ids.npy',mode='w+',dtype='int32',shape=(n,))
    raw16=ROOT/'Raw_DATASET/Network_dataset_16.csv';cut=int(pd.read_csv(raw16,usecols=['ts']).ts.max())
    storage={c:{'':0} for c in CATEGORICAL_COLUMNS};manifest=[];offset=0
    paths=sorted((ROOT/'data_split/Raw_DATASET/train').glob('*.csv'),key=lambda p:p.name.casefold())
    for path in paths:
        # Only timestamp/label metadata from existing train; no held-out evaluation read.
        old=pd.read_csv(path,usecols=['__time','label'],dtype={'__time':'int64','label':'int8'})
        local=0;raw_offset=0;begin=offset
        for raw in pd.read_csv(ROOT/'Raw_DATASET'/path.name,usecols=FEATURE_COLUMNS+['label','type','ts'],dtype='string',na_filter=False,chunksize=CHUNK):
            guard();t=pd.to_numeric(raw.ts).to_numpy(dtype='int64');keep=t<=cut;ids=np.flatnonzero(keep)+raw_offset;raw_offset+=len(raw);raw=raw.loc[keep]
            if raw.empty:continue
            y,_=validate_targets(raw);t=t[keep];end=offset+len(raw)
            assert np.array_equal(t,old.__time.iloc[local:local+len(raw)].to_numpy())
            assert np.array_equal(y.to_numpy(),old.label.iloc[local:local+len(raw)].to_numpy())
            clean=clean_features(raw);values=np.empty((len(raw),23),dtype='float64')
            for j,c in enumerate(FEATURE_COLUMNS):
                if c in storage:
                    vocab=storage[c]
                    for v in clean[c].unique():
                        if v not in vocab:vocab[v]=len(vocab)
                    values[:,j]=clean[c].map(vocab).to_numpy()
                else:values[:,j]=clean[c].to_numpy()
            cache[offset:end]=values;times[offset:end]=t;labels[offset:end]=y;source_rows[offset:end]=ids;offset=end;local+=len(raw)
        assert local==len(old)
        manifest.append(dict(file=path.name,start=begin,end=offset,raw_rows_scanned=raw_offset))
        print(f'Verified raw identities: {path.name} ({local:,})',flush=True)
        for a in (cache,times,labels,source_rows):a.flush()
        cache._mmap.close();cache=np.load(OUT/'clean_storage.npy',mmap_mode='r+')
    cache._mmap.close()
    assert offset==n
    # Histogram of unique timestamps, avoiding all-row sorting/inverse arrays.
    counts={}
    for a,b in blocks(n):
        t=np.asarray(times[a:b]);y=np.asarray(labels[a:b]);u,inv=np.unique(t,return_inverse=True);total=np.bincount(inv);pos=np.bincount(inv,weights=y)
        for k,v,p in zip(u,total,pos):
            old=counts.setdefault(int(k),[0,0]);old[0]+=int(v-p);old[1]+=int(p)
    unique=np.array(sorted(counts),dtype='int64');hist=np.array([counts[int(t)] for t in unique],dtype='int64');cum=np.vstack([np.zeros(2,dtype='int64'),hist.cumsum(axis=0)])
    folds=None
    for warmup in np.arange(.05,.96,.01):
        bounds=np.linspace(int(warmup*len(unique)),len(unique),6,dtype=int)
        if all(s<e and (cum[s]>0).all() and (cum[e]-cum[s]>0).all() for s,e in zip(bounds[:-1],bounds[1:])):
            folds=[]
            for i,(s,e) in enumerate(zip(bounds[:-1],bounds[1:]),1):
                folds.append(dict(fold=i,valid_start=int(unique[s]),valid_end=int(unique[e]) if e<len(unique) else int(unique[-1])+1,train_counts=cum[s].tolist(),validation_counts=(cum[e]-cum[s]).tolist()))
            break
    assert folds is not None
    dump('reconstruction.json',dict(train_rows=n,training_cut=cut,warmup=float(warmup),unique_timestamp_count=len(unique),folds=folds,files=manifest,feature_order=FEATURE_COLUMNS,storage_vocabularies=storage,identity_definition='filename + zero-based raw row; cache indices follow historical lexicographic processed-file order',historical_identity_limit='No original fold-index file or run-time checksum. Deterministic reconstruction verified against current saved timestamp/label sequence, conditional on unchanged original artifacts. Global category IDs are lossless storage only; fold model mappings are derived from training categories only.'))
    print('Fold reconstruction complete: '+json.dumps(folds),flush=True)
    return folds,storage

def audit_fold(fold,storage):
    started=time.perf_counter();number=fold['fold'];dest=OUT/f'fold_{number}';dest.mkdir()
    class DiskRows:
        def __init__(self,path):
            self.path=path;m=np.load(path,mmap_mode='r');self.offset=m.offset;m._mmap.close()
        def __getitem__(self,s):
            with self.path.open('rb') as f:
                f.seek(self.offset+s.start*23*8);return np.fromfile(f,dtype='float64',count=(s.stop-s.start)*23).reshape(-1,23)
    cache=DiskRows(OUT/'clean_storage.npy');times=np.load(OUT/'times.npy',mmap_mode='r');labels=np.load(OUT/'labels.npy',mmap_mode='r');n=len(times)
    numeric_indices=[FEATURE_COLUMNS.index(c) for c in NUMERICAL_COLUMNS]
    p=SharedPreprocessor();observed={c:set() for c in CATEGORICAL_COLUMNS}
    with tempfile.TemporaryDirectory(dir=dest,prefix='median_work_') as temp:
        work=Path(temp);handles=[(work/f'{i}.bin').open('wb') for i in range(12)];sizes=np.zeros(12,dtype='int64')
        try:
            for a,b in blocks(n):
                rows=np.asarray(cache[a:b])[np.asarray(times[a:b])<fold['valid_start']]
                for j,k in enumerate(numeric_indices):
                    v=rows[:,k];v=v[np.isfinite(v)];v.tofile(handles[j]);sizes[j]+=len(v)
                for c in observed:observed[c].update(rows[:,FEATURE_COLUMNS.index(c)].astype('int64').tolist())
        finally:
            for h in handles:h.close()
        if (sizes==0).any():raise ValueError('Fold has entirely missing numerical feature')
        p.medians=np.empty(12)
        for j,count in enumerate(sizes):
            guard();v=np.memmap(work/f'{j}.bin',dtype='float64',mode='r+',shape=(int(count),));low=(count-1)//2;high=count//2;v.partition((int(low),int(high)));p.medians[j]=v[low]/2+v[high]/2;v.flush();v._mmap.close()
    lookups={}
    for c,vocab in storage.items():
        known=sorted(v for v,code in vocab.items() if code in observed[c] and v!='');p.mappings[c]={v:i+2 for i,v in enumerate(known)}
        lookup=np.ones(len(vocab),dtype='int32');lookup[vocab['']]=0
        for v,code in p.mappings[c].items():lookup[vocab[v]]=code
        lookups[c]=lookup
    def numeric(rows):return p.numeric_before_scaling(pd.DataFrame(rows[:,numeric_indices],columns=NUMERICAL_COLUMNS))
    for a,b in blocks(n):
        rows=np.asarray(cache[a:b])[np.asarray(times[a:b])<fold['valid_start']]
        if len(rows):p.scaler.partial_fit(numeric(rows))
    assert int(p.scaler.n_samples_seen_)==sum(fold['train_counts'])
    joblib.dump(p,dest/'preprocessor.joblib')
    (dest/'config.json').write_text(json.dumps(dict(feature_order=FEATURE_COLUMNS,medians=p.medians.tolist(),mappings=p.mappings,scaler_mean=p.scaler.mean_.tolist(),scaler_scale=p.scaler.scale_.tolist(),train_rows=int(p.scaler.n_samples_seen_),model_input_dtype='float32'),indent=2))
    # Exact BLOB keys, not hashes; canonicalize signed zeros before byte conversion.
    db=sqlite3.connect(dest/'vectors.sqlite');db.execute('PRAGMA cache_size=-32768');db.execute('PRAGMA temp_store=FILE');db.execute('PRAGMA journal_mode=DELETE')
    db.execute('CREATE TABLE vectors (v BLOB PRIMARY KEY, train_n INTEGER NOT NULL, valid_n INTEGER NOT NULL) WITHOUT ROWID')
    for a,b in blocks(n):
        t=np.asarray(times[a:b]);keep=t<fold['valid_end'];rows=np.asarray(cache[a:b])[keep];t=t[keep]
        if not len(rows):continue
        output=np.array(rows,dtype='<f4',order='C');output[:,numeric_indices]=p.scaler.transform(numeric(rows)).astype('float32')
        for c,lookup in lookups.items():j=FEATURE_COLUMNS.index(c);output[:,j]=lookup[rows[:,j].astype('int64')]
        assert np.isfinite(output).all();output[output==0]=0
        train=t<fold['valid_start']
        db.executemany('INSERT INTO vectors VALUES(?,?,?) ON CONFLICT(v) DO UPDATE SET train_n=train_n+excluded.train_n,valid_n=valid_n+excluded.valid_n',((row.tobytes(),int(tr),int(not tr)) for row,tr in zip(output,train)))
        db.commit()
        if a%1000000==0:print(f'Fold {number}: exact-vector scan {a:,}/{n:,}',flush=True)
    count,trainrows,validrows=db.execute('SELECT count(*),coalesce(sum(train_n),0),coalesce(sum(valid_n),0) FROM vectors WHERE train_n>0 AND valid_n>0').fetchone()
    totals=db.execute('SELECT sum(train_n),sum(valid_n) FROM vectors').fetchone();assert totals==(sum(fold['train_counts']),sum(fold['validation_counts']))
    db.close();result=dict(**fold,overlapping_distinct_vectors=count,training_rows_in_overlap=trainrows,validation_rows_in_overlap=validrows,seconds=time.perf_counter()-started,comparison='exact complete 23-component finite float32 values; signed zero normalized; SQLite full bytes as primary key; no probabilistic hash',duplicates_removed=False)
    (dest/'overlap.json').write_text(json.dumps(result,indent=2));print('FOLD DONE '+json.dumps(result),flush=True)
    return result

def main():
    started=time.perf_counter();folders=[ROOT/'pre_processing',ROOT/'Model'];protected={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for folder in folders for p in folder.glob('*.py')}
    for p in (ROOT/'model_results/Raw_DATASET').glob('*'):
        if p.is_file():protected[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    stats={str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in list((ROOT/'Raw_DATASET').glob('*.csv'))+list((ROOT/'data_split/Raw_DATASET').rglob('*.csv'))}
    folds,storage=reconstruct();results=[]
    for fold in folds:results.append(audit_fold(fold,storage));gc.collect()
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v for p,v in protected.items())
    assert all([Path(p).stat().st_size,Path(p).stat().st_mtime_ns]==v for p,v in stats.items())
    dump('completed.json',dict(folds=results,total_seconds=time.perf_counter()-started,historical_sha256=protected,size_mtime_unchanged=True,no_model_training=True))
if __name__=='__main__':main()
