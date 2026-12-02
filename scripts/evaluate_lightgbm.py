"""Measure transfer of generated samples against the original LightGBM model."""
from pathlib import Path
import json, sys
import joblib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "src"))
from Model.baseline import verified_baseline
base=ROOT/'falsification_luqman'/'results'/'Raw_DATASET'/'attack_100k'
epsilon=float(sys.argv[1]) if len(sys.argv)>1 else .5
tag=f'eps_{epsilon:.2f}'.replace('.','p')
model=joblib.load(ROOT/'model_results'/'Raw_DATASET'/'lightgbm_model.joblib')
with np.load(base/'test_candidates_100k.npz',allow_pickle=False) as candidates:
    features=[str(x) for x in candidates['features']]
    original=candidates['X'].copy()
    original_source=candidates['source_file'].astype(str)
    original_rows=candidates['row_index'].copy()
attacked=pd.read_csv(base/f'pgd_test_{tag}_adversarial_prepared.csv')
if len(attacked)!=len(original) or not (attacked['label']==1).all():
    raise ValueError('Adversarial rows or true labels do not match the candidate sample')
if not np.array_equal(attacked['source_file'].astype(str).to_numpy(),original_source) or not np.array_equal(attacked['row_index'].to_numpy(),original_rows):
    raise ValueError('Adversarial row identities do not match the selected candidates')
if len(set(zip(original_source.tolist(), original_rows.tolist()))) != len(original):
    raise ValueError('The candidate sample contains duplicate test rows')
original_scores=model.predict_proba(pd.DataFrame(original,columns=features))[:,1]
if not (original_scores>=.5).all():
    raise ValueError('Selected rows include flows not originally detected as attacks by LightGBM')
attacked_scores=model.predict_proba(attacked[features])[:,1]
if not np.isfinite(attacked_scores).all(): raise ValueError('Nonfinite LightGBM scores')
attacked['lightgbm_original_score']=original_scores
attacked['lightgbm_adversarial_score']=attacked_scores
attacked['lightgbm_evasion_success']=(attacked_scores<.5).astype('int8')
success=int(attacked['lightgbm_evasion_success'].sum()); n=len(attacked)
matrix, baseline_path=verified_baseline()
if int(matrix[1,1])<n:
    raise ValueError('Saved test confusion matrix does not match the selected test population')
total=int(matrix.sum())
before=float((matrix[0,0]+matrix[1,1])/total)
after=float((matrix[0,0]+matrix[1,1]-success)/total)
report={'detector':'LightGBM','gradient_model':'MLP surrogate','baseline_report':str(baseline_path),'candidates':n,'true_label':1,'threshold':.5,'epsilon':epsilon,'selected_before':{'true_positive':n,'false_negative':0,'attack_accuracy':1.0},'selected_after':{'true_positive':n-success,'false_negative':success,'attack_accuracy':1-success/n},'evasion_successes':success,'evasion_success_rate':success/n,'selected_attack_accuracy_before':1.0,'selected_attack_accuracy_after':1-success/n,'full_test_rows':total,'full_test_accuracy_before':before,'full_test_accuracy_after_replacing_selected_rows':after,'interpretation':'Selected accuracy is attack recall on originally true-positive attack rows. Full-test after accuracy replaces only those selected predictions with adversarial predictions; all other predictions are unchanged. A feature-space change does not by itself prove a realizable network attack.'}
attacked.to_csv(base/f'lightgbm_{tag}_predictions.csv',index=False)
(base/f'lightgbm_{tag}_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
