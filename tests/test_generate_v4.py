import importlib.util
from pathlib import Path
import tempfile
import unittest
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import generate_v4 as g
import evaluation_contract_v4 as c

class GenerationTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.out=Path(self.tmp.name)/'run'
  self.binding={'model_identity':{'kind':'base'},'common_generation':{'do_sample':False},'messages':{'a':[{'role':'system','content':'S'},{'role':'user','content':'P'}]}}
  self.fp=g.reserve(self.out,self.binding);self.messages=self.binding['messages'];self.params={'do_sample':False,'max_new_tokens':2048};self.identity={'kind':'base'}
 def record(self):
  r=c.make_run_record('a',self.messages['a'],self.params,'raw text',self.identity);r['status']='generated';r['truncated']=False
  return r
 def test_resume_identical_only(self):
  self.assertEqual(g.reserve(self.out,self.binding),self.fp)
  with self.assertRaises(ValueError):g.reserve(self.out,{'different':1})
 def test_raw_record_roundtrip(self):
  r=self.record();g.train.write_new(g.record_path(self.out,'a'),{'run_fingerprint':self.fp,'record_sha256':g.train.canonical(r),'record':r})
  self.assertEqual(g.verified_records(self.out,self.fp,self.messages,self.params,self.identity)['a']['response'],'raw text')
  with self.assertRaises(ValueError):g.verified_records(self.out,self.fp,self.messages,{**self.params,'max_new_tokens':1024},self.identity)
 def test_tampered_raw_rejected(self):
  r=self.record();en={'run_fingerprint':self.fp,'record_sha256':g.train.canonical(r),'record':r};r['response']='changed'
  g.train.write_new(g.record_path(self.out,'a'),en)
  with self.assertRaises(ValueError):g.verified_records(self.out,self.fp,self.messages,self.params,self.identity)
 def test_foreign_record_rejected(self):
  g.train.write_new(self.out/'records/foreign.json',{})
  with self.assertRaises(ValueError):g.verified_records(self.out,self.fp,self.messages,self.params,self.identity)
 def test_final_no_overwrite(self):
  f=self.out/'summary.json';g.write_or_verify(f,{'n':1});g.write_or_verify(f,{'n':1})
  with self.assertRaises(ValueError):g.write_or_verify(f,{'n':2})
 def test_pair_input_and_params_equal(self):
  a=self.record();b=c.make_run_record('a',self.messages['a'],self.params,'other raw',{'kind':'adapter'})
  self.assertEqual(c.validate_paired_runs([a],[b])['paired_count'],1)
 def test_unsafe_ids_not_paths(self):
  self.assertEqual(g.record_path(self.out,'../../escape').parent,self.out/'records')
 def test_lock_exclusive(self):
  lock=self.out/'active.lock';lock.write_text('owner')
  with self.assertRaises(FileExistsError):lock.open('x')

if __name__=='__main__':unittest.main()
