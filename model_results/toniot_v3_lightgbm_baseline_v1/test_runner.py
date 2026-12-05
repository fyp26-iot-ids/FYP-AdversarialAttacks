"""Synthetic/filesystem/process tests only. Never fits or predicts a model."""
import unittest,tempfile,sys,os,time,json,subprocess
from pathlib import Path
from unittest.mock import patch
import runner_support as s
import runner as r

class TransactionTests(unittest.TestCase):
    def setUp(self):self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.ident={'configuration_sha256':'a','assignment_sha256':'b','code_sha256':{'runner.py':'c'}}
    def tearDown(self):self.temp.cleanup()
    def artifacts(self,d):
        d.mkdir(parents=True)
        for name in s.REQUIRED:(d/name).write_bytes(b'fixture-'+name.encode())
    def test_interrupted_atomic_json_preserves_old(self):
        p=self.root/'status.json';s.save(p,{'old':1})
        with patch.object(s.os,'replace',side_effect=OSError('interrupted')):
            with self.assertRaises(OSError):s.save(p,{'new':2})
        self.assertEqual(s.read(p),{'old':1})
    def test_incomplete_fold_not_resumable(self):
        d=self.root/'fold';self.artifacts(d);(d/'predictions.npy').unlink()
        with self.assertRaises(OSError):s.seal(d,self.ident,1)
        self.assertFalse(s.verified(d,self.ident,1)[0])
    def test_manifest_is_last_commit_marker(self):
        d=self.root/'fold';self.artifacts(d)
        with patch.object(s.os,'replace',side_effect=OSError('manifest interruption')):
            with self.assertRaises(OSError):s.seal(d,self.ident,1)
        self.assertFalse(s.verified(d,self.ident,1)[0])
    def test_hash_and_identity_mismatch(self):
        d=self.root/'fold';self.artifacts(d);s.seal(d,self.ident,1)
        self.assertTrue(s.verified(d,self.ident,1)[0])
        self.assertFalse(s.verified(d,dict(self.ident,assignment_sha256='other'),1)[0])
        self.assertFalse(s.verified(d,dict(self.ident,configuration_sha256='other'),1)[0])
        (d/'metrics.json').write_bytes(b'corrupted')
        self.assertFalse(s.verified(d,self.ident,1)[0])
    def test_publish_flushes_and_finalizes(self):
        tmp=self.root/'x.tmp';dst=self.root/'x';tmp.write_bytes(b'valid');s.publish(tmp,dst)
        self.assertEqual(dst.read_bytes(),b'valid');self.assertFalse(tmp.exists())
    def test_publish_never_overwrites(self):
        tmp=self.root/'x.tmp';dst=self.root/'x';tmp.write_text('new');dst.write_text('valid')
        with self.assertRaises(RuntimeError):s.publish(tmp,dst)
        self.assertEqual(dst.read_text(),'valid')
    def test_archive_retains_invalid_evidence(self):
        d=self.root/'fold';self.artifacts(d);before=s.sha(d/'model.txt');a=s.archive(d,self.root/'archive','test hash mismatch')
        self.assertFalse(d.exists());self.assertEqual(s.sha(a/'model.txt'),before);self.assertEqual(s.read(a/'archive_reason.json')['reason'],'test hash mismatch')
    def test_recover_completed_attempt_and_preserve_valid_fold(self):
        a=self.root/'attempts/fold_1_abc';self.artifacts(a);s.seal(a,self.ident,1)
        run=self.root/'run';run.mkdir()
        with patch.object(r,'OUT',self.root):r.recover_attempts(self.ident,run)
        final=self.root/'fold_1';self.assertTrue(s.verified(final,self.ident,1)[0]);before=s.sha(final/'completion.json')
        b=self.root/'attempts/fold_1_other';self.artifacts(b);s.seal(b,self.ident,1)
        with patch.object(r,'OUT',self.root):r.recover_attempts(self.ident,run)
        self.assertEqual(s.sha(final/'completion.json'),before);self.assertFalse(b.exists())
    @unittest.skipUnless(os.name=='nt','Windows lock')
    def test_supervisor_skips_valid_completed_fold(self):
        d=self.root/'fold_1';self.artifacts(d);s.seal(d,self.ident,1);before=s.sha(d/'completion.json')
        with patch.object(r,'OUT',self.root),patch.object(r,'identity',return_value=self.ident),patch.object(r,'verify_inputs',return_value={}),patch.object(r,'native_parameters'),patch.object(r,'guard'),patch.object(r,'monitor_worker') as monitor:
            r.supervise('pilot',1,'syntheticresume')
            monitor.assert_not_called()
        self.assertEqual(s.sha(d/'completion.json'),before)
        self.assertEqual(s.read(self.root/'status.json')['state'],'pilot_complete_awaiting_review')
    @unittest.skipUnless(os.name=='nt','Windows lock')
    def test_supervisor_archives_invalid_fold_before_retry(self):
        d=self.root/'fold_1';self.artifacts(d);s.seal(d,self.ident,1);(d/'metrics.json').write_text('bad')
        def fake_worker(k,attempt):
            for name in s.REQUIRED:(attempt/name).write_bytes(b'synthetic-output')
            s.save(attempt/'ready.json',dict(identity=self.ident,fold=k))
        with patch.object(r,'OUT',self.root),patch.object(r,'identity',return_value=self.ident),patch.object(r,'verify_inputs',return_value={}),patch.object(r,'native_parameters'),patch.object(r,'guard'),patch.object(r,'monitor_worker',side_effect=fake_worker) as monitor:
            r.supervise('pilot',1,'syntheticretry');self.assertEqual(monitor.call_count,1)
        self.assertTrue(s.verified(self.root/'fold_1',self.ident,1)[0])
        archived=list((self.root/'archive').glob('fold_1_*'));self.assertEqual(len(archived),1);self.assertEqual((archived[0]/'metrics.json').read_text(),'bad')
    def test_unsealed_attempt_archived(self):
        d=self.root/'attempts/fold_2_abc';self.artifacts(d);run=self.root/'run';run.mkdir()
        with patch.object(r,'OUT',self.root):r.recover_attempts(self.ident,run)
        self.assertFalse((self.root/'fold_2').exists());self.assertFalse(d.exists())

@unittest.skipUnless(os.name=='nt','Windows lifecycle')
class LifecycleTests(unittest.TestCase):
    def setUp(self):self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()
    def test_active_lock_rejected_and_released_lock_reusable(self):
        with s.RunLock(self.root):
            with self.assertRaises(RuntimeError):
                with s.RunLock(self.root):pass
        with s.RunLock(self.root):pass
    def test_stale_pid_reuse_and_live_metadata(self):
        import psutil
        s.save(self.root/'lock_owner.json',dict(pid=os.getpid(),created=0,state='running'))
        with s.RunLock(self.root):pass
        s.save(self.root/'lock_owner.json',dict(pid=os.getpid(),created=psutil.Process().create_time(),state='running'))
        with self.assertRaises(RuntimeError):
            with s.RunLock(self.root):pass
    def test_abrupt_owner_death_releases_os_lock(self):
        code="import sys,time;from pathlib import Path;from runner_support import RunLock;d=Path(sys.argv[1]);lock=RunLock(d);lock.__enter__();(d/'ready').write_text('yes');time.sleep(30)"
        child=subprocess.Popen([sys.executable,'-B','-c',code,str(self.root)],cwd=Path(s.__file__).parent)
        try:
            end=time.monotonic()+10
            while not (self.root/'ready').exists() and time.monotonic()<end:time.sleep(.02)
            self.assertTrue((self.root/'ready').exists());child.kill();child.wait(timeout=5)
            with s.RunLock(self.root) as lock:self.assertEqual(lock.previous['state'],'running')
        finally:
            if child.poll() is None:child.kill();child.wait()
    def test_status_detects_abandoned_owner(self):
        s.save(self.root/'status.json',dict(state='running',current_fold=1))
        s.save(self.root/'lock_owner.json',dict(pid=os.getpid(),created=0,state='running'))
        self.assertEqual(s.inspect_status(self.root)['state'],'abandoned')
        self.assertEqual(s.read(self.root/'status.json')['state'],'running')
    def test_job_close_terminates_worker(self):
        child=subprocess.Popen([sys.executable,'-B','-c','import time;time.sleep(30)'])
        try:
            job=s.KillJob();job.attach(child);job.close();child.wait(timeout=5);self.assertIsNotNone(child.returncode)
        finally:
            if child.poll() is None:child.kill();child.wait()
    def test_supervisor_kill_terminates_job_child(self):
        import psutil
        code="import sys,time,subprocess,json;from pathlib import Path;from runner_support import KillJob;job=KillJob();c=subprocess.Popen([sys.executable,'-B','-c','import time;time.sleep(30)']);job.attach(c);Path(sys.argv[1]).write_text(str(c.pid));time.sleep(30)"
        owner=subprocess.Popen([sys.executable,'-B','-c',code,str(self.root/'childpid')],cwd=Path(s.__file__).parent);pid=None
        try:
            end=time.monotonic()+10
            while not (self.root/'childpid').exists() and time.monotonic()<end:time.sleep(.02)
            self.assertTrue((self.root/'childpid').exists());pid=int((self.root/'childpid').read_text());owner.kill();owner.wait(timeout=5)
            end=time.monotonic()+5
            while psutil.pid_exists(pid) and time.monotonic()<end:time.sleep(.02)
            self.assertFalse(psutil.pid_exists(pid))
        finally:
            if owner.poll() is None:owner.kill();owner.wait()

class MetricTests(unittest.TestCase):
    def test_exact_disk_auc_matches_sklearn_with_ties(self):
        import numpy as np
        from sklearn.metrics import roc_auc_score,average_precision_score
        for scores in ([.2,.2,.8,.8,.5,.5],[.5]*6,[0.,1.,.99,.01,.2,.9]):
            with tempfile.TemporaryDirectory() as tmp:
                d=Path(tmp);p=np.zeros(6,dtype=r.PRED_DTYPE);p['row']=np.arange(6);p['label']=[0,1,0,1,1,0];p['probability']=scores
                np.save(d/'pred.npy',p);v=s.exact_auc(d/'pred.npy',d/'sort.sqlite')
                self.assertAlmostEqual(v['roc_auc'],roc_auc_score(p['label'],scores),places=14)
                self.assertAlmostEqual(v['pr_auc'],average_precision_score(p['label'],scores),places=14)
    def test_multi_chunk_exact_metrics(self):
        import numpy as np
        from sklearn.metrics import roc_auc_score,average_precision_score
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);rng=np.random.default_rng(42);p=np.zeros(40005,dtype=r.PRED_DTYPE);p['label']=rng.integers(0,2,len(p));p['probability']=rng.integers(0,100,len(p))/100
            np.save(d/'pred.npy',p);m=s.exact_auc(d/'pred.npy',d/'auc.sqlite')
            self.assertAlmostEqual(m['roc_auc'],roc_auc_score(p['label'],p['probability']),places=14)
            self.assertAlmostEqual(m['pr_auc'],average_precision_score(p['label'],p['probability']),places=14)
    def test_confusion_metrics_match_reference(self):
        import numpy as np
        from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,precision_score,recall_score,confusion_matrix
        y=np.array([0,0,0,1,1,1]);pred=np.array([0,1,0,1,1,0]);m=s.confusion_metrics(confusion_matrix(y,pred))
        self.assertEqual(m['accuracy'],accuracy_score(y,pred));self.assertEqual(m['balanced_accuracy'],balanced_accuracy_score(y,pred));self.assertEqual(m['macro_f1'],f1_score(y,pred,average='macro'))

if __name__=='__main__':unittest.main(verbosity=2)


