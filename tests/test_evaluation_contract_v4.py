import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('contract', ROOT / 'scripts/evaluation_contract_v4.py')
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)

class ContractTests(unittest.TestCase):
    def setUp(self):
        self.q = [{'id': 'a', 'prompt': '请规划任务。', 'question_type': 'plain_natural_requirement',
                   'accept_methods': ['PBSE'], 'references': {'secret': 'do not send'}, 'source': {'secret': 'do not send'}}]
        self.params = {'temperature': 0, 'max_new_tokens': 2048, 'precision': '8bit',
                       'chat_template_sha256': 'template', 'tokenizer_sha256': 'tokenizer', 'thinking': False}
        messages = c.build_test_messages('中性system', self.q)['a']
        self.run = c.make_run_record('a', messages, self.params, '另一合理方法；有效工作；直接依赖', 'base')
        self.review = {'id': 'a', 'reviewer': 'independent reviewer',
            **{k: self.run[k] for k in ('input_fingerprint', 'generation_fingerprint', 'response_sha256')},
            'metrics': {m: {'status': 'scored', 'score': s, 'reason': '人工语义判断', 'evidence': [e]}
                for m, s, e in [('method', 0, '另一合理方法'), ('work', .8, '有效工作'), ('dependency', 1, '直接依赖')]}}

    def test_only_system_prompt(self):
        self.assertEqual(c.build_test_messages('S', self.q), {'a': [{'role':'system','content':'S'}, {'role':'user','content':'请规划任务。'}]})

    def test_duplicates_fail_without_silent_drop(self):
        q = copy.deepcopy(self.q[0]); q['id'] = 'b'; q['prompt'] = '  请规划任务。 \n'
        with self.assertRaises(c.ContractError): c.build_test_messages('S', self.q+[q])
        with self.assertRaises(c.ContractError): c.validate_questions(self.q+self.q)

    def test_unicode_whitespace_and_unknown_group(self):
        self.assertEqual(c.normalized_prompt('a\n b'), c.normalized_prompt('a b'))
        q = copy.deepcopy(self.q); q[0]['question_type'] = 'guessed'
        with self.assertRaises(c.ContractError): c.validate_questions(q)

    def test_pair_excludes_identity_not_precision(self):
        other = c.make_run_record('a', self.run['messages'], {**self.params, 'model':'adapter'}, 'different answer', 'adapter')
        self.assertEqual(c.validate_paired_runs([self.run],[other])['paired_count'],1)
        other = c.make_run_record('a', self.run['messages'], {**self.params, 'precision':'4bit'}, 'x','adapter')
        with self.assertRaises(c.ContractError): c.validate_paired_runs([self.run],[other])

    def test_changed_prompt_and_run_tampering(self):
        other = copy.deepcopy(self.run); other['messages'][1]['content'] = 'different'
        with self.assertRaises(c.ContractError): c.validate_run(other)
        other = c.make_run_record('a',c.build_test_messages('changed',self.q)['a'],self.params,'x','adapter')
        with self.assertRaises(c.ContractError): c.validate_paired_runs([self.run],[other])
        with self.assertRaises(c.ContractError): c.validate_paired_runs([self.run],[])

    def test_method_does_not_gate_other_metrics(self):
        result = c.aggregate(self.q,[self.run],[self.review],'中性system')['groups']['plain_natural_requirement']['metrics']
        self.assertEqual([result[m]['mean'] for m in c.METRICS],[0,.8,1])

    def test_alternative_not_automatically_rejected(self):
        self.review['metrics']['method']['score']=1
        result=c.aggregate(self.q,[self.run],[self.review],'中性system')
        self.assertEqual(result['groups']['plain_natural_requirement']['metrics']['method']['mean'],1)
        # accept_methods deliberately contains PBSE; external judgment overrides label matching.

    def test_missing_reviews_not_zero(self):
        q = {'id':'b','prompt':'另一个任务','question_type':'plain_natural_requirement'}
        result=c.aggregate(self.q+[q],[self.run],[self.review],'中性system')['groups']['plain_natural_requirement']
        self.assertEqual(result['n_questions'],2)
        self.assertEqual(result['n_missing_reviews'],1)
        self.assertEqual(result['metrics']['work']['mean'],.8)
        self.assertEqual(result['metrics']['work']['coverage'],.5)
        self.assertEqual(result['complete_case_n'],1)

    def test_pending_and_na_denominators(self):
        self.review['metrics']['method']={'status':'pending','score':None,'reason':'需复核','evidence':[]}
        self.review['metrics']['dependency']={'status':'not_applicable','score':None,'reason':'无可比较信息流','evidence':[]}
        r=c.aggregate(self.q,[self.run],[self.review],'中性system')['groups']['plain_natural_requirement']
        self.assertIsNone(r['metrics']['method']['mean']); self.assertEqual(r['metrics']['method']['n_pending'],1)
        self.assertIsNone(r['metrics']['dependency']['mean']);self.assertEqual(r['metrics']['dependency']['n_not_applicable'],1)
        self.assertEqual(r['complete_case_n'],0)

    def test_empty_groups_explicit(self):
        r=c.aggregate(self.q,[],[],'中性system')
        self.assertEqual(r['groups']['formal_or_code']['n_questions'],0)
        self.assertIsNone(r['groups']['formal_or_code']['metrics']['work']['mean'])
        self.assertIsNone(r['groups']['plain_natural_requirement']['metrics']['work']['mean'])

    def test_review_provenance_and_evidence(self):
        for key in ('input_fingerprint','generation_fingerprint','response_sha256'):
            r=copy.deepcopy(self.review);r[key]='bad'
            with self.assertRaises(c.ContractError):c.load_semantic_reviews([r],[self.run])
        r=copy.deepcopy(self.review);r['metrics']['work']['evidence']=['fabricated quote']
        with self.assertRaises(c.ContractError):c.load_semantic_reviews([r],[self.run])
        with self.assertRaises(c.ContractError):c.load_semantic_reviews([self.review,self.review],[self.run])

    def test_invalid_scores(self):
        for value in [-.1,1.1,True,float('nan'),float('inf'),'1']:
            r=copy.deepcopy(self.review);r['metrics']['work']['score']=value
            with self.assertRaises(c.ContractError):c.load_semantic_reviews([r],[self.run])
        r=copy.deepcopy(self.review);r['metrics'].pop('dependency')
        with self.assertRaises(c.ContractError):c.load_semantic_reviews([r],[self.run])

    def test_positive_requires_evidence_and_na_restriction(self):
        r=copy.deepcopy(self.review);r['metrics']['work']['evidence']=[]
        with self.assertRaises(c.ContractError):c.load_semantic_reviews([r],[self.run])
        r=copy.deepcopy(self.review);r['metrics']['method']={'status':'not_applicable','score':None,'reason':'x','evidence':[]}
        with self.assertRaises(c.ContractError):c.load_semantic_reviews([r],[self.run])

    def test_external_file_load(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Path(folder)/'reviews.json';f.write_text(json.dumps([self.review],ensure_ascii=False),encoding='utf-8')
            self.assertIn('a',c.load_semantic_reviews(f,[self.run]))

    def test_dataset_input_binding(self):
        with self.assertRaises(c.ContractError):c.aggregate(self.q,[self.run],[self.review],'different system')
        with self.assertRaises(c.ContractError):c.input_fingerprint(self.run['messages']+[{'role':'assistant','content':'leak'}])
        with self.assertRaises(c.ContractError):c.generation_fingerprint({'model':'x'})

if __name__ == '__main__':
    unittest.main()
