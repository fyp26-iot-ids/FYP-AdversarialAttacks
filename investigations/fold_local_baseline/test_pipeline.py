import unittest,tempfile,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from pipeline import fit_fold,transform_only,FEATURE_COLUMNS,NUMERICAL_COLUMNS
from pre_processing.preprocess import CATEGORICAL_COLUMNS,BOOLEAN_COLUMNS

def fixture():
    d={c:['1','3','5'] for c in NUMERICAL_COLUMNS}
    d.update({c:['tcp','tcp','udp'] for c in CATEGORICAL_COLUMNS})
    d.update({c:['F','T','-'] for c in BOOLEAN_COLUMNS})
    d.update(ts=['1','2','3'],label=['0','1','1'],type=['normal','dos','dos'])
    return pd.DataFrame(d)
class FoldTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.raw=fixture();self.p=fit_fold(self.raw,self.root/'fold')
    def tearDown(self):self.tmp.cleanup()
    def test_train_statistics(self):
        np.testing.assert_array_equal(self.p.medians,np.full(12,3.))
        self.assertEqual(int(self.p.scaler.n_samples_seen_),3)
    def test_validation_does_not_change_fit(self):
        before=joblib.hash(self.p);v=self.raw.copy();v['duration']='999999';v['proto']='UNSEEN'
        out=transform_only(self.p,v)
        self.assertTrue((out.proto==1).all());self.assertEqual(before,joblib.hash(self.p))
    def test_output_and_invalid_bytes(self):
        v=self.raw.copy();v['src_bytes']='0.0.0.0';o=transform_only(self.p,v)
        self.assertEqual(list(o),FEATURE_COLUMNS);self.assertEqual(len(o.columns),23)
        self.assertFalse({'label','type','ts','uid'}&set(o));self.assertTrue(np.isfinite(o.to_numpy()).all())
    def test_reloaded_and_fresh_folds(self):
        restored=joblib.load(self.root/'fold/preprocessor.joblib')
        pd.testing.assert_frame_equal(transform_only(restored,self.raw),transform_only(self.p,self.raw))
        other=self.raw.copy();other['duration']='7';p=fit_fold(other,self.root/'other')
        self.assertNotEqual(p.medians[NUMERICAL_COLUMNS.index('duration')],self.p.medians[NUMERICAL_COLUMNS.index('duration')])
if __name__=='__main__':unittest.main()
