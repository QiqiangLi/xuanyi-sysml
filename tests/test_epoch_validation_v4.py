import importlib.util
import json
import pathlib
import random
import sys
import tempfile
import types
import unittest

MODULE = pathlib.Path(__file__).resolve().parents[1] / 'scripts' / 'epoch_validation_v4.py'
spec = importlib.util.spec_from_file_location('v4_epoch', MODULE)
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


def good(raw='{"方法":"PBSE","工作":[],"依赖":[]}'):
    return dict(raw=raw, input_tokens=20, output_tokens=10, input_truncated=False, truncated=False)


class EpochTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        self.path = self.root / 'validation.json'
        self.items = [dict(id=str(i), prompt='Visible ' + str(i),
            validation_role='name_legality' if i < 3 else 'method_suitability',
            evaluation=dict(affects_stop=i < 3, secret_rubric='DO NOT INJECT')) for i in range(6)]
        self.path.write_text(json.dumps(dict(items=self.items)), encoding='utf-8')

    def run_case(self, generate, epoch=1):
        return v.run_epoch(self.path, 'Same explicit system', epoch, self.root/'out', generate,
                           dict(model='fake', checkpoint='fake-epoch'))

    def test_import_no_gpu_modules(self):
        self.assertNotIn('torch', sys.modules)
        self.assertNotIn('transformers', sys.modules)

    def test_all_six_and_no_rubric_injection(self):
        calls=[]
        def gen(messages):
            calls.append(messages)
            return good()
        summary=self.run_case(gen)
        self.assertEqual(len(calls), 6)
        self.assertTrue(summary['should_stop_for_name'])
        self.assertFalse(summary['semantic_suitability_evaluated'])
        self.assertNotIn('DO NOT INJECT',json.dumps(calls))
        self.assertTrue(all(m[0]['content']=='Same explicit system' for m in calls))
        pending=json.loads((self.root/'out/epoch_001/suitability_review_pending.json').read_text())
        self.assertEqual(len(pending),3)
        self.assertTrue(all(x['status']=='pending_review' for x in pending))

    def test_suitability_wrong_names_not_stop_gate(self):
        calls=[]
        def gen(messages):
            calls.append(messages)
            return good() if len(calls)<=3 else good('{"方法":"unknown"}')
        self.assertTrue(self.run_case(gen)['should_stop_for_name'])

    def test_name_failure_still_attempts_six(self):
        calls=[]
        def gen(messages):
            calls.append(messages)
            return good('{"方法":"unknown"}') if len(calls)==1 else good()
        summary=self.run_case(gen)
        self.assertEqual(len(calls),6)
        self.assertEqual(summary['name_pass_count'],2)
        self.assertEqual(summary['status'],'continue')

    def test_truncated_even_if_name_present_never_success(self):
        for field in ['input_truncated','truncated']:
            def gen(messages):
                x=good();x[field]=True;return x
            summary=self.run_case(gen, epoch=1 if field=='input_truncated' else 2)
            self.assertEqual(summary['status'],'diagnostic_failed')
            self.assertFalse(summary['should_stop_for_name'])

    def test_error_preserves_raw_and_runs_remaining(self):
        calls=[]
        class PartialError(ValueError):raw='partial raw'
        def gen(messages):
            calls.append(messages)
            if len(calls)==4:raise PartialError('input too long; no truncation')
            return good()
        summary=self.run_case(gen)
        self.assertEqual(len(calls),6)
        self.assertFalse(summary['should_stop_for_name'])
        record=json.loads((self.root/'out/epoch_001/answer_04.json').read_text())
        self.assertEqual(record['raw'],'partial raw')
        self.assertIn('input too long',record['error'])

    def test_contract_failure_preserves_returned_raw(self):
        summary=self.run_case(lambda _:dict(raw='saved even though invalid contract'))
        self.assertEqual(summary['status'],'diagnostic_failed')
        record=json.loads((self.root/'out/epoch_001/answer_01.json').read_text())
        self.assertEqual(record['raw'],'saved even though invalid contract')

    def test_refuse_overwrite(self):
        self.run_case(lambda _:good())
        before=(self.root/'out/epoch_001/summary.json').read_bytes()
        with self.assertRaises(FileExistsError):self.run_case(lambda _:good())
        self.assertEqual(before,(self.root/'out/epoch_001/summary.json').read_bytes())

    def test_nested_duplicate_and_descriptive_names_fail(self):
        for i,raw in enumerate(['{"工作":[{"方法":"PBSE"}]}',
                               '{"方法":"PBSE","方法":"SYSMOD"}',
                               '{"方法":"PBSE or SYSMOD"}',
                               '{"方法":"not PBSE"}'],1):
            self.assertFalse(self.run_case(lambda _, r=raw:good(r),i)['should_stop_for_name'])

    def test_later_json_error_not_name_error(self):
        # Retains original name-only policy; JSON failure separately recorded.
        summary=self.run_case(lambda _:good('{"方法":"PBSE","工作":BROKEN'))
        self.assertTrue(summary['should_stop_for_name'])
        record=json.loads((self.root/'out/epoch_001/answer_01.json').read_text())
        self.assertFalse(record['method_inspection']['json_valid'])

    def test_invalid_roles_fail_before_output(self):
        self.items[5]['validation_role']='name_legality'
        self.path.write_text(json.dumps(dict(items=self.items)),encoding='utf-8')
        with self.assertRaises(ValueError):self.run_case(lambda _:good())
        self.assertFalse((self.root/'out').exists())

    def test_generation_state_restored_on_exception(self):
        m1=types.SimpleNamespace(training=True,gradient_checkpointing=True)
        m2=types.SimpleNamespace(training=False,gradient_checkpointing=False)
        class Model:
            config=types.SimpleNamespace(use_cache=False)
            generation_config=types.SimpleNamespace(use_cache=False)
            def modules(self):return [m1,m2]
            def eval(self):m1.training=False;m2.training=False
        class FakeTorch:
            rng='original'
            cuda=types.SimpleNamespace(is_available=lambda:False)
            def get_rng_state(self):return self.rng
            def set_rng_state(self,x):self.rng=x
            def inference_mode(self):
                from contextlib import nullcontext
                return nullcontext()
        model=Model();torch=FakeTorch();state=random.getstate()
        with self.assertRaises(RuntimeError):
            with v.preserve_generation_state(model,torch):
                self.assertFalse(m1.training)
                self.assertFalse(m1.gradient_checkpointing)
                self.assertTrue(model.config.use_cache)
                torch.rng='changed';random.random();raise RuntimeError('fake')
        self.assertEqual(torch.rng,'original')
        self.assertEqual(random.getstate(),state)
        self.assertTrue(m1.training);self.assertFalse(m2.training)
        self.assertTrue(m1.gradient_checkpointing);self.assertFalse(m2.gradient_checkpointing)
        self.assertFalse(model.config.use_cache)


if __name__=='__main__':unittest.main()
