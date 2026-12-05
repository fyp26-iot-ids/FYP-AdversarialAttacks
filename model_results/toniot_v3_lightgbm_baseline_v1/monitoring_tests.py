import unittest,tempfile,subprocess,sys,time,json,os
from pathlib import Path
from unittest.mock import patch
import psutil
from monitoring import ProcessTreeMonitor,memory_breach,stage_event,RSS_LIMIT_MIB
class MonitoringTests(unittest.TestCase):
 def test_threshold(self):
  self.assertEqual(RSS_LIMIT_MIB,1000)
  self.assertFalse(memory_breach({'processes':[dict(rss_mib=1000,peak_working_set_mib=1000)]}))
  self.assertTrue(memory_breach({'processes':[dict(rss_mib=1000.1,peak_working_set_mib=1000.1)]}))
 def test_history(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);stage_event(p,'loading');before=(p/'stages.jsonl').read_bytes();stage_event(p,'boosting')
   self.assertTrue((p/'stages.jsonl').read_bytes().startswith(before))
   rows=[json.loads(x) for x in (p/'stages.jsonl').read_text().splitlines()]
   self.assertEqual([r['stage'] for r in rows],['loading','boosting']);self.assertLessEqual(rows[0]['monotonic'],rows[1]['monotonic'])
 def test_access_denied_fails_closed(self):
  m=ProcessTreeMonitor(os.getpid())
  with patch('monitoring.psutil.Process',side_effect=psutil.AccessDenied()):
   self.assertRaises(psutil.AccessDenied,m.sample)
 def test_dummy_interpreter_allocation(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)
   code="import sys,time,json,os,psutil;from pathlib import Path;p=Path(sys.argv[1]);(p/'id').write_text(json.dumps(dict(pid=os.getpid(),created=psutil.Process().create_time(),token='test')));\nwhile not (p/'go').exists():time.sleep(.02)\nx=bytearray(64*1024*1024)\nfor i in range(0,len(x),4096):x[i]=1\n(p/'ready').touch()\ntime.sleep(30)"
   c=subprocess.Popen([sys.executable,'-B','-c',code,t]);m=ProcessTreeMonitor(c.pid)
   try:
    deadline=time.monotonic()+15
    while not (p/'id').exists():
     self.assertLess(time.monotonic(),deadline);time.sleep(.05)
    record=json.loads((p/'id').read_text());self.assertRaises(RuntimeError,m.register_worker,record,'wrong')
    bad=dict(record,created=record['created']+1);self.assertRaises(RuntimeError,m.register_worker,bad,'test')
    m.register_worker(record,'test');base=m.sample()['worker']['rss_mib'];(p/'go').touch()
    while not (p/'ready').exists():
     self.assertLess(time.monotonic(),deadline);time.sleep(.05)
    snap=m.sample();self.assertGreater(snap['worker']['rss_mib']-base,40)
    self.assertIn(record['pid'],[x['pid'] for x in memory_breach(snap,base+32)])
    self.assertGreaterEqual(snap['tree_rss_mib'],snap['worker']['rss_mib'])
    print('Dummy evidence:',json.dumps(dict(launcher_pid=c.pid,interpreter_pid=record['pid'],baseline_mib=base,allocated_rss_mib=snap['worker']['rss_mib'],tree_mib=snap['tree_rss_mib'])))
   finally:m.stop_tree();c.wait(timeout=10)
if __name__=='__main__':unittest.main(verbosity=2)
