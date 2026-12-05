import unittest,tempfile,hashlib,os
from pathlib import Path
from portable_paths import input_path,verify_input
class PortabilityTests(unittest.TestCase):
 def test_relocated_folder_with_spaces_and_new_timestamp(self):
  with tempfile.TemporaryDirectory(prefix='friend laptop ') as t:
   p=Path(t)/'model_results'/'fixture';p.parent.mkdir();p.write_bytes(b'fixture')
   os.utime(p,(100,100))
   expected=dict(bytes=7,sha256=hashlib.sha256(b'fixture').hexdigest(),mtime_ns=0)
   self.assertEqual(verify_input(t,'D:/FYP-AdversarialAttacks/model_results/fixture',expected),p.resolve())
 def test_wrong_root_rejected(self):
  self.assertRaises(ValueError,input_path,Path.cwd(),'E:/other/fixture')
 def test_traversal_rejected(self):
  self.assertRaises(ValueError,input_path,Path.cwd(),'D:/FYP-AdversarialAttacks/../secret')
 def test_corruption_and_missing_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'fixture';p.write_bytes(b'bad')
   expected=dict(bytes=3,sha256=hashlib.sha256(b'yes').hexdigest())
   self.assertRaises(RuntimeError,verify_input,t,'D:/FYP-AdversarialAttacks/fixture',expected)
   self.assertRaises(FileNotFoundError,verify_input,t,'D:/FYP-AdversarialAttacks/missing',expected)
if __name__=='__main__':unittest.main(verbosity=2)
