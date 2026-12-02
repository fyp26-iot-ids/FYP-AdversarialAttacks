"""Export the fitted training-only preprocessor in Luqman's artifact format."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "src"))
import joblib
from pre_processing.preprocess import BOOLEAN_COLUMNS,CATEGORICAL_COLUMNS,FEATURE_COLUMNS,NUMERICAL_COLUMNS
from Model.preprocessor_artifact import preprocessing_artifact

source=preprocessing_artifact()
processor=joblib.load(source)
raw=sorted((ROOT/'Raw_DATASET').glob('*.csv'),key=lambda p:int(p.stem.rsplit('_',1)[-1]))
if len(raw)<3: raise ValueError('At least three numbered Zeek CSV files are required.')
train_end=max(1,min(len(raw)-2,int(len(raw)*.7)))
artifact={'dataset':'Raw_DATASET','raw_training_files':[p.name for p in raw[:train_end]],'numerical_columns':NUMERICAL_COLUMNS,'categorical_columns':CATEGORICAL_COLUMNS,'boolean_columns':BOOLEAN_COLUMNS,'feature_columns':FEATURE_COLUMNS,'medians':processor.medians,'mappings':processor.mappings,'scaler':processor.scaler}
out=ROOT/'falsification_luqman'/'results'/'Raw_DATASET'/'attack_preprocessor.joblib'
out.parent.mkdir(parents=True,exist_ok=True);joblib.dump(artifact,out)
print(f'Saved matching training preprocessor: {out}')
