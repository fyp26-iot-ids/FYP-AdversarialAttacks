from pathlib import Path
import sys,importlib.util,json,hashlib
R=Path(__file__).resolve().parents[2];O=R/'model_results/toniot_v3_lightgbm_baseline_v1'
sys.path.insert(0,str(R))
spec=importlib.util.spec_from_file_location('runner',O/'runner.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
import numpy as np,pandas as pd,joblib
from sklearn.utils.class_weight import compute_sample_weight
from pre_processing.preprocess import FEATURE_COLUMNS,CATEGORICAL_COLUMNS
cfg=r.verify_inputs(False);r.native_parameters(cfg)
x=np.array(np.load(r.BASE/'clean_storage.npy',mmap_mode='r')[:257])
storage=r.read(r.BASE/'reconstruction.json')['storage_vocabularies']
checks=[]
for k in range(1,6):
 p=joblib.load(r.V3/f'post_preprocessing_overlap/fold_{k}/preprocessor.joblib');before=joblib.hash(p)
 clean=pd.DataFrame(x,columns=FEATURE_COLUMNS)
 for c in CATEGORICAL_COLUMNS:
  reverse={v:s for s,v in storage[c].items()};clean[c]=[reverse[int(v)] for v in x[:,FEATURE_COLUMNS.index(c)]]
 expected=p.transform(clean).to_numpy(dtype='<f4');expected[expected==0]=0
 actual=r.transform(p,x,storage)
 assert actual.tobytes()==expected.tobytes()
 parts=np.concatenate([r.transform(p,x[:37],storage),r.transform(p,x[37:],storage)])
 assert parts.tobytes()==actual.tobytes() and joblib.hash(p)==before
 checks.append(f'fold {k}: 257-row transform equals saved implementation byte-for-byte; chunk independence; preprocessor unchanged')
y=np.array([0,0,1,1,1,1,1],dtype='int8');counts=np.bincount(y)
assert np.array_equal((len(y)/(2*counts[y])).astype('float32'),compute_sample_weight('balanced',y).astype('float32'))
checks.append('balanced weights match sklearn float32 weights')
assert ((np.array([.499999,.5,.500001])>=cfg['threshold']).astype(int)==[0,1,1]).all()
checks.append('Attack threshold >=0.5')
folds=np.load(r.V3/'fold_assignments.npy',mmap_mode='r');labels=np.load(r.BASE/'labels.npy',mmap_mode='r');counts=np.zeros((5,2),dtype='int64')
assert len(folds)==len(labels)==cfg['rows']
for a in range(0,len(folds),20000):
 f=np.array(folds[a:a+20000]);y=np.array(labels[a:a+20000]);assert np.isin(f,[1,2,3,4,5]).all() and np.isin(y,[0,1]).all()
 counts+=np.bincount((f.astype('int64')-1)*2+y,minlength=10).reshape(5,2)
groupfold=np.load(r.V3/'group_fold.npy',mmap_mode='r');rowgroups=np.load(R/'model_results/group_aware_folds_v1/row_group_ids.npy',mmap_mode='r')
assert len(rowgroups)==len(folds)
for a in range(0,len(folds),20000):assert np.array_equal(folds[a:a+20000],groupfold[rowgroups[a:a+20000]])
checks.append('every row fold agrees with original group-to-fold mapping')
v=r.read(r.V3/'validation_report.json')
assert counts.tolist()==[[p['normal'],p['attack']] for p in v['per_fold']]
checks.append('all row assignments and labels valid; full class counts equal reviewed validation report')
assert not (O/'run.lock').exists() and not any((O/f'fold_{k}').exists() for k in range(1,6))
r.save(O/'preparation_validation.json',dict(passed=True,training_started=False,checks=checks,fold_class_counts=counts.tolist(),runner_sha256=r.sha(O/'runner.py'),note='Transform-only checks; no Dataset construction, model fit, prediction or metric evaluation. Native full-data memory feasibility unmeasured.'))
print(json.dumps(checks,indent=2))


