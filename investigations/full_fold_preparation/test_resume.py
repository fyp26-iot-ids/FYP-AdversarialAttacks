import tempfile,sqlite3,json,hashlib
from pathlib import Path
import numpy as np
import resume as audit

def main():
    with tempfile.TemporaryDirectory() as name:
        audit.OUT=Path(name);audit.CHUNK=4
        np.save(audit.OUT/'clean_storage.npy',np.ones((20,23)))
        np.save(audit.OUT/'times.npy',np.arange(20,dtype='int64'))
        np.save(audit.OUT/'labels.npy',np.tile([0,1],10).astype('int8'))
        fold=dict(fold=1,valid_start=10,valid_end=20,train_counts=[5,5],validation_counts=[5,5])
        storage={c:{'':0,'known':1} for c in audit.CATEGORICAL_COLUMNS}
        audit.STOP_AFTER_CHUNKS=1
        try:audit.audit_fold(fold,storage)
        except RuntimeError as e:assert str(e)=='Synthetic test interruption'
        else:raise AssertionError('Interruption did not occur')
        db=sqlite3.connect(audit.OUT/'fold_1/vectors.sqlite')
        assert db.execute('SELECT next_row FROM resume_state').fetchone()[0]==4
        assert db.execute('SELECT sum(train_n)+sum(valid_n) FROM vectors').fetchone()[0]==4
        db.close()
        fitted=audit.OUT/'fold_1/preprocessor.joblib';before=hashlib.sha256(fitted.read_bytes()).hexdigest()
        audit.STOP_AFTER_CHUNKS=None
        result=audit.audit_fold(fold,storage)
        assert result['overlapping_distinct_vectors']==1
        assert result['training_rows_in_overlap']==result['validation_rows_in_overlap']==10
        assert hashlib.sha256(fitted.read_bytes()).hexdigest()==before
        report=audit.OUT/'fold_1/overlap.json';stamp=report.stat().st_mtime_ns
        assert audit.audit_fold(fold,storage)==result
        assert report.stat().st_mtime_ns==stamp
    print('PASS: interrupted cursor/count atomicity; resumed exact totals; preprocessing reuse; completed-fold skip')
if __name__=='__main__':main()
