import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tempfile, unittest
from pathlib import Path
import numpy as np
from Model.disk_statistics import DiskValues

class DiskStatisticsTest(unittest.TestCase):
 def test_exact_statistics_match_numpy(self):
  rng=np.random.default_rng(42)
  for values in (np.array([42.]),np.array([1.,4.]),np.array([1.,1.,1.,2.,2.,3.]),rng.normal(size=10007)):
   with tempfile.TemporaryDirectory() as directory:
    store=DiskValues(Path(directory)/'values.bin')
    for chunk in np.array_split(values,4):store.append(chunk)
    result=store.describe()
    self.assertEqual(result['observed_values'],len(values))
    np.testing.assert_allclose([result['min'],result['q01'],result['q99'],result['max']], [values.min(),*np.quantile(values,[.01,.99]),values.max()],rtol=1e-14,atol=1e-14)
if __name__=='__main__':unittest.main()
