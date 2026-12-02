import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys
import types

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('train_v4_bf16_io_test',ROOT/'scripts/train_v4_bf16_io.py')
t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)

class StagedRunnerTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
  self.oldroot=t.ROOT;t.ROOT=self.root;self.addCleanup(setattr,t,'ROOT',self.oldroot)
  self.model=self.root/'model';self.model.mkdir();(self.model/'config.json').write_text('{}')
  train=[{'id':'train','messages':[{'role':'system','content':'S'},{'role':'user','content':'train prompt'},{'role':'assistant','content':json.dumps({'方法':'OPM','工作':[],'依赖':[]})}]}]
  self.train=self.root/'train.json';self.train.write_text(json.dumps(train))
  self.val=self.root/'val.json';self.val.write_text(json.dumps({'items':[{'id':str(i),'prompt':'val '+str(i)} for i in range(4)]}))
  self.system=self.root/'system.txt';self.system.write_text('S')
  self.cfg={**t.FIXED,'train_file':str(self.train),'validation_file':str(self.val),'system_file':str(self.system),'model_path':str(self.model),'model_files':{'config.json':t.sha(self.model/'config.json')},'output_dir':str(self.root/'runs'/'trial'),'max_length':1024,'max_input_tokens':4096,'max_new_tokens':2048,'max_memory':{'0':'20GiB'},'gate_config':{'question_ids':['0','1','2','3'],'required_passes':4}}
  self.config=self.root/'config.json';self.save()
 def save(self):self.config.write_text(json.dumps(self.cfg))
 def test_config_fixed_four_and_manifest(self):
  cfg,rows,tasks,system=t.check_config(self.config);self.assertEqual(len(tasks),4)
  self.cfg['gate_config']['required_passes']=3;self.save()
  with self.assertRaises(t.RunnerError):t.check_config(self.config)
 def test_all_settings_explicit(self):
  del self.cfg['accum'];self.save()
  with self.assertRaises(t.RunnerError):t.check_config(self.config)
 def test_model_tamper(self):
  (self.model/'config.json').write_text('{"changed":true}')
  with self.assertRaises(t.RunnerError):t.check_config(self.config)
 def test_data_overlap_and_system(self):
  d=json.loads(self.val.read_text());d['items'][0]['prompt']='train prompt';self.val.write_text(json.dumps(d))
  with self.assertRaises(t.RunnerError):t.check_config(self.config)
 def test_output_guard(self):
  self.cfg['output_dir']=str(self.root/'v3');self.save()
  with self.assertRaises(t.RunnerError):t.check_config(self.config)
 def test_accumulation_last_partial(self):
  self.assertEqual([t.accumulation_divisor(i,6,4) for i in range(1,7)],[4,4,4,4,2,2])
  self.assertEqual(t.accumulation_divisor(1,1,4),1)
 def test_no_overwrite(self):
  f=self.root/'x';t.write_new(f,{'a':1})
  with self.assertRaises(FileExistsError):t.write_new(f,{'a':2})
 def test_init_and_hash_guard(self):
  with patch.object(t,'CODE_FILES',('train_v4_bf16_io.py',)):
   t.initialize(self.config);t.frozen(self.config)
   with self.assertRaises(FileExistsError):t.initialize(self.config)
   self.train.write_text(self.train.read_text()+' ')
   with self.assertRaises(t.RunnerError):t.frozen(self.config)
 def make_checkpoint(self):
  ck=t.checkpoint(self.cfg,1);ck.mkdir(parents=True);(ck/'adapter_config.json').write_text('{}');(ck/'training_state.pt').write_bytes(b'dummy non-executable')
  t.write_new(ck/'checkpoint_manifest.json',{'epoch':1,'run_fingerprint':'fp','files':t.files_manifest(ck)});return ck
 def test_checkpoint_tamper(self):
  ck=self.make_checkpoint();t.verify_checkpoint(self.cfg,1,'fp');(ck/'training_state.pt').write_bytes(b'changed')
  with self.assertRaises(t.RunnerError):t.verify_checkpoint(self.cfg,1,'fp')
 def test_gate_pending_cannot_resume(self):
  ck=self.make_checkpoint();v=ck.parent/'validation';v.mkdir();t.write_new(v/'answers.json',{'epoch':1,'run_fingerprint':'fp','checkpoint_manifest_sha256':t.sha(ck/'checkpoint_manifest.json'),'answers':[{'id':str(i),'messages':[{'role':'system','content':'S'},{'role':'user','content':'val '+str(i)}]} for i in range(4)]})
  rv=self.root/'review.json';t.write_new(rv,{})
  module=types.ModuleType('epoch_semantic_gate_v4')
  for status,action,allowed in [('pending_review','pause',False),('failed','pause',False),('passed','stop',False),('not_met','continue',True)]:
   module.decide_gate=lambda *a,s=status,b=action:{'status':s,'action':b}
   with patch.dict(sys.modules,{'epoch_semantic_gate_v4':module}):
    if allowed:self.assertEqual(t.check_previous(self.cfg,2,'fp',rv),ck)
    else:
     with self.assertRaises(t.RunnerError):t.check_previous(self.cfg,2,'fp',rv)
 def test_authorization_bound_to_config(self):
  f=self.root/'auth.json';t.write_new(f,{'allow_gpu':True,'config_sha256':t.canonical(self.cfg),'epochs':[1]})
  t.authorize(f,self.cfg,1)
  with self.assertRaises(t.RunnerError):t.authorize(f,self.cfg,2)

if __name__=='__main__':unittest.main()
