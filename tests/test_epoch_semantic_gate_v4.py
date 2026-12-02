import copy, hashlib, importlib.util, json, pathlib, tempfile, unittest
P=pathlib.Path(__file__).resolve().parents[1]/'scripts/epoch_semantic_gate_v4.py'
spec=importlib.util.spec_from_file_location('gate',P);g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
class GateTests(unittest.TestCase):
 def setUp(self):
  self.c={'question_ids':['a','b','c','d'],'required_passes':4}
  self.a={'epoch':2,'run_fingerprint':'frozen-run','answers':[{'id':i,'messages':[{'role':'user','content':i}], 'raw':'{"方法":"OOSEM"}', 'status':'generated','input_truncated':False,'truncated':False} for i in self.c['question_ids']]}
  self.h='fixture_hash';self.r={'epoch':2,'run_fingerprint':'frozen-run','answers_sha256':self.h,'decisions':[{'id':x['id'],'raw_sha256':hashlib.sha256(x['raw'].encode()).hexdigest(),'input_sha256':g.canonical(x['messages']),'applicable':True,'reviewer':'independent_review','rationale':'Method suits this task because its object responsibilities implement the specified need.'} for x in self.a['answers']]}
 def gate(self):return g.decide_gate(self.a,self.r,self.c,self.h)
 def test_all_bound_pass(self):self.assertEqual(self.gate()['status'],'passed')
 def test_missing_review_pauses(self):
  self.r['decisions'].pop();s=self.gate();self.assertEqual(s['status'],'pending_review');self.assertEqual(s['action'],'pause')
 def test_none_review_pauses(self):self.assertEqual(g.decide_gate(self.a,None,self.c,self.h)['status'],'pending_review')
 def test_rejected_semantics_continue_only_after_all_reviewed(self):
  self.r['decisions'][0]['applicable']=False;self.assertEqual(self.gate()['status'],'not_met')
  self.r['decisions'].pop();self.assertEqual(self.gate()['status'],'pending_review')
 def test_stale_answer_and_epoch_fail(self):
  self.r['answers_sha256']='old';self.assertEqual(self.gate()['status'],'failed')
  self.r['answers_sha256']=self.h;self.r['epoch']=1;self.assertEqual(self.gate()['status'],'failed')
 def test_item_hash_and_input_hash_fail(self):
  self.r['decisions'][0]['raw_sha256']='old';self.assertEqual(self.gate()['status'],'failed')
  self.setUp();self.r['decisions'][0]['input_sha256']='other';self.assertEqual(self.gate()['status'],'failed')
 def test_illegal_name_despite_approval_not_pass(self):
  self.a['answers'][0]['raw']='{"方法":"none"}';self.r['decisions'][0]['raw_sha256']=hashlib.sha256(self.a['answers'][0]['raw'].encode()).hexdigest();self.assertEqual(self.gate()['status'],'not_met')
 def test_threshold_explicit_and_allN(self):
  self.c['required_passes']=3;self.assertEqual(self.gate()['status'],'failed')
  del self.c['required_passes'];self.assertEqual(self.gate()['status'],'failed')
 def test_truncation_and_duplicate_fail(self):
  self.a['answers'][0]['truncated']=True;self.assertEqual(self.gate()['status'],'failed')
  self.setUp();self.r['decisions'].append(self.r['decisions'][0]);self.assertEqual(self.gate()['status'],'failed')
 def test_work_scores_ignored(self):
  self.r['decisions'][0]['work_score']=0;self.r['decisions'][0]['dependency_score']=0
  self.assertEqual(self.gate()['status'],'passed')
 def test_missing_review_evidence_fail(self):
  self.r['decisions'][0]['rationale']='';self.assertEqual(self.gate()['status'],'failed')
 def test_disk_snapshots_and_refuse_overwrite(self):
  with tempfile.TemporaryDirectory() as t:
   p=pathlib.Path(t);ap=p/'a.json';cp=p/'c.json';rp=p/'r.json'
   ap.write_text(json.dumps(self.a));cp.write_text(json.dumps(self.c));self.r['answers_sha256']=hashlib.sha256(ap.read_bytes()).hexdigest();rp.write_text(json.dumps(self.r))
   result=g.evaluate_gate(ap,rp,cp,p/'out');self.assertEqual(result['status'],'passed');self.assertEqual((p/'out/answers.input.json').read_bytes(),ap.read_bytes())
   with self.assertRaises(FileExistsError):g.evaluate_gate(ap,rp,cp,p/'out')
 def test_malformed_file_preserved(self):
  with tempfile.TemporaryDirectory() as t:
   p=pathlib.Path(t);(p/'a').write_text('broken json')
   s=g.evaluate_gate(p/'a',None,p/'missing',p/'out');self.assertEqual(s['status'],'failed');self.assertEqual((p/'out/answers.input.json').read_text(),'broken json')
if __name__=='__main__':unittest.main()
