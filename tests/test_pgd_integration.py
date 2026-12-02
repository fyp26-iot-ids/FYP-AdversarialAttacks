import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json, os, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path
import hashlib
import joblib
import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pre_processing.preprocess import FEATURE_COLUMNS, NUMERICAL_COLUMNS, CATEGORICAL_COLUMNS, BOOLEAN_COLUMNS
from scripts.train_surrogate import MLP

class IntegrationTest(unittest.TestCase):
 def test_pgd_against_lightgbm(self):
  with tempfile.TemporaryDirectory(dir=ROOT,prefix='.pgd-test-') as temp:
   root=Path(temp); (root/'scripts').mkdir(); (root/'src'/'pre_processing').mkdir(parents=True); (root/'src'/'Model').mkdir(); (root/'falsification_luqman').mkdir()
   for name in ('attack_pgd_test_100k.py','select_test_candidates_100k.py','evaluate_lightgbm.py'):
    shutil.copy2(ROOT/'scripts'/name,root/'scripts'/name)
   shutil.copy2(ROOT/'src'/'pre_processing'/'preprocess.py',root/'src'/'pre_processing'/'preprocess.py')
   shutil.copy2(ROOT/'src'/'Model'/'baseline.py',root/'src'/'Model'/'baseline.py')
   n=80; raw=pd.DataFrame({c:np.arange(n,dtype=float)+1 for c in NUMERICAL_COLUMNS})
   raw['src_port']=np.arange(n)+1000;raw['dst_port']=80;raw['src_pkts']=np.arange(n)+1;raw['src_bytes']=(np.arange(n)+1)*10;raw['src_ip_bytes']=raw['src_bytes']+raw['src_pkts']*40
   scaled=raw[NUMERICAL_COLUMNS].copy()
   for col in NUMERICAL_COLUMNS:
    if col not in ('src_port','dst_port'): scaled[col]=np.log1p(scaled[col])
   scaler=StandardScaler().fit(scaled.to_numpy()); vals=scaler.transform(scaled.to_numpy())
   x=pd.DataFrame(index=raw.index)
   for i,col in enumerate(NUMERICAL_COLUMNS): x[col]=vals[:,i]
   for col in CATEGORICAL_COLUMNS: x[col]=2
   for col in BOOLEAN_COLUMNS: x[col]=0
   x=x[FEATURE_COLUMNS].astype('float32'); y=(np.arange(n)>=40).astype('int8')
   model=LGBMClassifier(n_estimators=20,min_child_samples=1,verbosity=-1,n_jobs=1).fit(x,y)
   split=root/'data_split'/'Raw_DATASET'/'test';split.mkdir(parents=True)
   frame=x.copy();frame['label']=y;frame['type']=np.where(y,'attack','normal');frame['__time']=np.arange(n);frame.to_csv(split/'test.csv',index=False)
   result=root/'model_results'/'Raw_DATASET';result.mkdir(parents=True);model_path=result/'lightgbm_model.joblib';joblib.dump(model,model_path)
   matrix=confusion_matrix(y,(model.predict_proba(x)[:,1]>=.5).astype(int),labels=[0,1]).tolist()
   test_path=split/'test.csv'; test_files=[{'name':test_path.name,'size':test_path.stat().st_size,'mtime_ns':test_path.stat().st_mtime_ns}]
   (result/'metrics.json').write_text(json.dumps({'model_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest(),'final_test_rows':n,'test_files':test_files,'test_confusion_matrix_labels_0_1':matrix}))
   out=root/'falsification_luqman'/'results'; (out/'Raw_DATASET').mkdir(parents=True)
   mlp=MLP(len(FEATURE_COLUMNS));torch.manual_seed(42)
   torch.save({'state_dict':mlp.state_dict(),'mu':np.zeros(len(FEATURE_COLUMNS),dtype=np.float32),'sd':np.ones(len(FEATURE_COLUMNS),dtype=np.float32),'features':FEATURE_COLUMNS},out/'mlp_final.pt')
   mappings={c:{'tcp':2,'http':2} for c in CATEGORICAL_COLUMNS}
   joblib.dump({'scaler':scaler,'mappings':mappings},out/'Raw_DATASET'/'attack_preprocessor.joblib')
   direct=['src_port','dst_port','duration','src_bytes','src_pkts','src_ip_bytes']
   constraints={'features':{},'prepared_bounds':{},'src_ip_bytes_rule':{'header_min':35,'header_max':45},'dst_port_by_proto_service':[{'proto':'tcp','service':'http','observed_ports':[80]}]}
   for c in direct:
    i=NUMERICAL_COLUMNS.index(c);constraints['features'][c]={'min':float(raw[c].min())*.9,'max':float(raw[c].max())*1.1};constraints['prepared_bounds'][c]={'min':float(x[c].min()),'max':float(x[c].max())}
   (out/'Raw_DATASET'/'constraints.json').write_text(json.dumps(constraints))
   env=os.environ.copy();env['PGD_SAMPLE_SIZE']='10';env['OMP_NUM_THREADS']='1'
   for script,args in [('select_test_candidates_100k.py',[]),('attack_pgd_test_100k.py',['0.5']),('evaluate_lightgbm.py',['0.5'])]:
    p=subprocess.run([sys.executable,str(root/'scripts'/script),*args],cwd=root,env=env,capture_output=True,text=True,timeout=120)
    self.assertEqual(p.returncode,0,f'{script}:\n{p.stdout}\n{p.stderr}')
   report=json.loads((out/'Raw_DATASET'/'attack_100k'/'lightgbm_eps_0p50_results.json').read_text())
   self.assertEqual(report['candidates'],10);self.assertEqual(report['selected_attack_accuracy_before'],1)
   self.assertAlmostEqual(report['full_test_accuracy_before']-report['full_test_accuracy_after_replacing_selected_rows'],report['evasion_successes']/n)
   self.assertTrue(0<=report['evasion_successes']<=10)
if __name__=='__main__':unittest.main()
