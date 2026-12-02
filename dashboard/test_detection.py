import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import io
import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.preprocessing import StandardScaler

from Model.detect import predict_csv
from pre_processing.preprocess import (BOOLEAN_COLUMNS, CATEGORICAL_COLUMNS,
                                       FEATURE_COLUMNS, NUMERICAL_COLUMNS, clean_features)
from pre_processing.preprocess_shared import SharedPreprocessor


class DetectionTests(unittest.TestCase):
    def test_real_preprocessor_model_and_unlabeled_csv(self):
        data = {name: [str(i + 1) for i in range(20)] for name in NUMERICAL_COLUMNS}
        data.update({name: ['tcp' if i % 2 else 'udp' for i in range(20)] for name in CATEGORICAL_COLUMNS})
        data.update({name: ['T' if i % 2 else 'F' for i in range(20)] for name in BOOLEAN_COLUMNS})
        frame = pd.DataFrame(data)[FEATURE_COLUMNS]
        processor = SharedPreprocessor()
        processor.medians = np.ones(len(NUMERICAL_COLUMNS))
        processor.mappings = {name: {'tcp': 2, 'udp': 3} for name in CATEGORICAL_COLUMNS}
        cleaned = clean_features(frame)
        processor.scaler = StandardScaler().fit(processor.numeric_before_scaling(cleaned))
        features = processor.transform(cleaned)
        model = LGBMClassifier(n_estimators=5, min_child_samples=1, verbosity=-1).fit(features, [i % 2 for i in range(20)])
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / 'detector.joblib'
            joblib.dump({'version': 1, 'model': model, 'preprocessor': processor,
                         'feature_names': list(features.columns)}, bundle)
            result = predict_csv(frame.to_csv(index=False).encode(), bundle)
            self.assertEqual(result['total'], 20)
            self.assertEqual(result['attacks'] + result['normal'], 20)
            self.assertTrue(all(0 <= row['attack_probability'] <= 1 for row in result['rows']))
            with self.assertRaisesRegex(ValueError, 'Missing required feature'):
                predict_csv(frame.drop(columns=[FEATURE_COLUMNS[0]]).to_csv(index=False).encode(), bundle)
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                predict_csv(b'a,a\n1,2\n', bundle)
            with self.assertRaisesRegex(FileNotFoundError, 'not ready'):
                predict_csv(b'', Path(directory) / 'missing.joblib')


if __name__ == '__main__':
    unittest.main()
