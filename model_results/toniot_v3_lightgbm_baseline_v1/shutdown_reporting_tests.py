import unittest,ast,tempfile,json,sys,csv,time,uuid,os
from pathlib import Path
from types import SimpleNamespace
from contextlib import nullcontext
from unittest.mock import Mock
from monitoring import shutdown_actions,memory_breach,append_event
class ShutdownTests(unittest.TestCase):
 def test_original_reason_survives_cleanup(self):
  called=[]
  def fail():raise RuntimeError('cleanup failed')
  reason,errors=shutdown_actions('RSS exceeded',[('kill',fail),('next',lambda:called.append(True))])
  self.assertEqual(reason,'RSS exceeded');self.assertEqual(len(errors),1);self.assertEqual(called,[True])
 def test_cleanup_only_failure_is_reported(self):
  def fail():raise OSError('disk full')
  reason,errors=shutdown_actions(None,[('report',fail)])
  self.assertIn('disk full',reason);self.assertEqual(len(errors),1)
 def test_success(self):self.assertEqual(shutdown_actions(None,[('ok',lambda:None)]),(None,[]))
 def test_monitor_memory_stop_not_masked_by_live_members(self):
  # Execute the production monitor with fake processes: no interpreter/model launch.
  source=Path(__file__).with_name('runner.py')
  tree=ast.parse(source.read_text(encoding='utf-8-sig'))
  fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='monitor_worker')
  with tempfile.TemporaryDirectory() as t:
   d=Path(t);child=Mock(pid=123,returncode=None)
   child.poll.side_effect=lambda:child.returncode
   def stop():child.returncode=15
   child.kill.side_effect=stop;child.wait.side_effect=lambda **kw:child.returncode
   offender=dict(pid=124,created=1,rss_mib=1152.2,peak_working_set_mib=1152.2)
   monitor=Mock(root=dict(pid=123,created=1),worker=dict(pid=124,created=1))
   monitor.sample.return_value=dict(worker=offender,processes=[offender],tree_rss_mib=1156.2)
   monitor.stop_tree.side_effect=stop
   def save(p,o):p.write_text(json.dumps(o))
   def require(ok,message):
    if not ok:raise RuntimeError(message)
   env=dict(__file__=str(source),Path=Path,sys=sys,csv=csv,time=time,uuid=uuid,os=os,ROOT=d,OUT=d,subprocess=SimpleNamespace(Popen=Mock(return_value=child)),shutil=SimpleNamespace(disk_usage=lambda p:SimpleNamespace(free=100*2**30)),ProcessTreeMonitor=lambda pid:monitor,KillJob=lambda:nullcontext(SimpleNamespace(attach=lambda c:None)),save=save,read=lambda p:json.loads(p.read_text()),append_event=append_event,memory_breach=memory_breach,shutdown_actions=shutdown_actions,require=require)
   exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),env)
   with self.assertRaisesRegex(RuntimeError,'Stop condition: process RSS'):
    env['monitor_worker'](1,d)
   result=json.loads((d/'resources.json').read_text())
   self.assertIn('1152.2',result['reason']);self.assertNotIn('Launcher exited',result['reason']);self.assertEqual(result['rss_limit_mib'],1000)
if __name__=='__main__':unittest.main(verbosity=2)
