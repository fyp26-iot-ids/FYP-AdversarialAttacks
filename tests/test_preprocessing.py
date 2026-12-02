import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tempfile, unittest
from pathlib import Path
import pandas as pd
from pre_processing.preprocess import EXPECTED_COLUMNS,NUMERICAL_COLUMNS,BOOLEAN_COLUMNS
from pre_processing.preprocess_shared import run_pipeline

ROOT=Path(__file__).resolve().parents[1]
class PreprocessingTest(unittest.TestCase):
 def test_three_chronological_files_save_matching_preprocessor(self):
  with tempfile.TemporaryDirectory(dir=ROOT,prefix='.preprocess-test-') as temp:
   base=Path(temp); raw=base/'raw'; raw.mkdir()
   for file in range(1,4):
    rows=[]
    for i in range(30):
     row={column:'' for column in EXPECTED_COLUMNS}
     for column in NUMERICAL_COLUMNS:row[column]=str(i+1)
     for column in BOOLEAN_COLUMNS:row[column]='F'
     row.update(ts=str(file*1000+i),label=str(i%2),type='scanning' if i%2 else 'normal',proto='tcp',service='http',conn_state='SF')
     rows.append(row)
    pd.DataFrame(rows,columns=EXPECTED_COLUMNS).to_csv(raw/f'Network_dataset_{file}.csv',index=False)
   out=base/'prepared';run_pipeline(raw,out)
   self.assertTrue((out/'preprocessor.joblib').is_file())
   for name in ('train','validation','test'):
    self.assertTrue(list((out/name).glob('*.csv')))
if __name__=='__main__':unittest.main()
