#!/usr/bin/env python3
"""Serial, resumable V4 formal generation. No model is loaded by check/import.
Use --kind base|adapter with identical --train-config and --test-file.
Adapter is selected from the four validated epochs using exact V4 scores.
One immutable generated answer per ID, with raw text preserved. runs.json is
directly consumable by evaluation_contract_v4. Failed attempts stay in errors/
and their questions remain pending for the next invocation.
No accept_methods/references/source metadata is passed to model.
"""
import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
from uuid import uuid4
import train_v4_bf16_io as train
import evaluation_contract_v4 as contract
from epoch_validation_v4 import generate_one
import v4_epoch_review as review
from generate_v4_bf16_io import (record_path, reserve, tokenizer_manifest,
                                   verified_records, write_or_verify)
from v4_train_questions import run_binding


def validate_selection(cfg, fp, scores_dir, validation_file, system):
    run = Path(cfg['output_dir'])
    spec = train.read(validation_file)
    declared = {q['id']: {'prompt': q['prompt'], 'references': q['references']}
                for q in spec['items']}
    runner_manifest = run / review.RUN_BINDING
    if runner_manifest.exists() and train.sha(validation_file) != train.read(runner_manifest)['validation']:
        raise ValueError('validation file does not match this training run')
    if review._references(run) != declared:
        raise ValueError('validation file differs from the frozen references')
    completed = len(list(run.glob('epoch_[0-9][0-9][0-9]/training_complete.json')))
    state = review.decision(run, completed)
    if state['action'] != 'ready_to_score':
        raise ValueError(f'four validated candidates required: {state["action"]}')
    method_reviews = review.review_archive(run)
    scores = {}
    evidence = {}
    for epoch in state['candidate_epochs']:
        path = scores_dir / f'epoch_{epoch:03d}_score.json'
        report = train.read(path)
        manifest = train.checkpoint(cfg, epoch) / 'checkpoint_manifest.json'
        checkpoint_sha = train.sha(manifest)
        if (report['epoch'], report['checkpoint_sha256'], report['reference_version'],
                report['reference_file_sha256']) != (epoch, checkpoint_sha, spec['version'],
                                                    train.sha(validation_file)):
            raise ValueError(f'epoch {epoch} score provenance mismatch')
        items = {row['id']: row for row in report['questions']}
        if len(report['questions']) != len(declared) or items.keys() != declared.keys():
            raise ValueError(f'epoch {epoch} score question set mismatch')
        for ident, question in declared.items():
            path_raw = review._answer_path(run / 'validation', epoch, ident)
            raw = review._saved_record(path_raw)
            note = method_reviews.get(str(epoch), {}).get(ident)
            reading = review.read_answer(raw, note)
            if not reading['resolved'] or items[ident]['chosen_method'] != reading['chosen_method']:
                raise ValueError(f'epoch {epoch} method reading differs from scoring: {ident}')
            if (items[ident]['answer_sha256'] != raw['answer_sha256']
                    or raw['checkpoint_sha256'] != checkpoint_sha
                    or raw['messages'] != [{'role':'system', 'content':system},
                                           {'role':'user', 'content':question['prompt']}]):
                raise ValueError(f'epoch {epoch} score answer provenance mismatch: {ident}')
        total = sum(Fraction(item['score_exact']) for item in items.values()) / len(items)
        if total != Fraction(report['macro']['score_exact']):
            raise ValueError(f'epoch {epoch} score arithmetic mismatch')
        scores[epoch] = total
        evidence[epoch] = {'score_exact': str(total), 'score_sha256': train.sha(path)}
    winner = max(scores, key=lambda epoch: (scores[epoch], -epoch))
    return train.verify_checkpoint(cfg, winner, fp), winner, evidence


def prepare(args):
    runner_manifest = args.run_dir / review.RUN_BINDING
    if runner_manifest.exists():
        binding = train.read(runner_manifest)
        files = [('config', args.train_config), ('training', args.train_file)]
        if 'test' in binding:
            files.append(('test', args.test_file))
        for key, path in files:
            if train.sha(path) != binding[key]:
                raise ValueError(f'{key} file does not match this training run')
    cfg = train.read(args.train_config)
    cfg.update(train_file=str(args.train_file.resolve()), output_dir=str(args.run_dir.resolve()))
    rows = train.read(args.train_file)
    frozen = run_binding(cfg, rows)
    if frozen != train.read(args.run_dir / 'training_binding.json'):
        raise ValueError('training inputs no longer match the run')
    fp = train.canonical(frozen)
    system = rows[0]['messages'][0]['content']
    questions = train.read(args.test_file)
    messages = contract.build_test_messages(system, questions)
    if not questions:
        raise ValueError('empty formal test')
    out = Path(args.out).resolve()
    epoch = None
    if args.kind == 'adapter':
        if args.scores_dir is None or args.validation_file is None:
            raise ValueError('adapter needs --scores-dir and --validation-file')
        adapter, epoch, selection = validate_selection(
            cfg, fp, args.scores_dir, args.validation_file, system)
        identity = {'kind':'adapter', 'epoch':epoch, 'checkpoint':str(adapter),
                    'checkpoint_manifest_sha256':train.sha(adapter/'checkpoint_manifest.json'),
                    'selection':{str(k):v for k,v in selection.items()}}
    else:
        adapter = None
        identity = {'kind':'base', 'base_manifest_sha256':train.canonical(cfg['model_files'])}
    # Actual generation flags are fixed, not implicit CLI defaults.
    common={'bits':cfg['bits'],'dtype':'bfloat16','do_sample':False,'num_beams':1,
      'enable_thinking':False,'max_new_tokens':2048,'max_input_tokens':cfg['max_input_tokens'],
      'device_map':'auto','max_memory':cfg['max_memory'],
      'base_manifest_sha256':train.canonical(cfg['model_files']),
      'tokenizer_files_sha256':train.canonical(tokenizer_manifest(cfg)),
      'system_sha256':train.canonical(system)}
    if cfg['max_new_tokens']!=2048:raise ValueError('formal max_new_tokens must be 2048')
    binding={'training_run_fingerprint':fp,'test_file_sha256':train.sha(args.test_file),
      'messages':messages,'common_generation':common,'model_identity':identity,
      'tool_hashes':{n:train.sha(Path(__file__).with_name(n)) for n in ('generate_v4_grouped.py','train_v4_bf16_io.py','generate_v4_bf16_io.py','evaluation_contract_v4.py','epoch_validation_v4.py','v4_epoch_review.py')},
      'runtime_versions':train.versions()}
    return cfg,questions,messages,out,adapter,binding

def load_models(cfg, adapter):
    model, tokenizer = train.load_base(cfg)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False, local_files_only=True)
    model.eval()
    model.config.use_cache = True
    return model, tokenizer


def generate(args):
    cfg,questions,messages,out,adapter,binding=prepare(args)
    train.authorize(args.launch_authorization,cfg,binding['model_identity'].get('epoch', 1))
    fp=reserve(out,binding)
    # Exclusive per-run process lock. Crashed process leaves lock for coordinator
    # inspection; never silently delete a lock or launch a concurrent duplicate.
    lock=out/'active.lock'
    with lock.open('x',encoding='utf-8') as f:f.write(str(os.getpid()))
    try:
        params={**binding['common_generation'],'runtime_versions':binding['runtime_versions']}
        identity=binding['model_identity'];records=verified_records(out,fp,messages,params,identity)
        pending=[q for q in questions if q['id'] not in records]
        errors_dir = out / 'errors'
        n_errors = 0
        if pending:
            import torch
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise ValueError('CUDA bf16 required')
            model, tokenizer = load_models(cfg, adapter)
            for q in pending:
                ident=q['id'];raw='';status='generation_error';info={'input_truncated':False,'truncated':False}
                try:
                    generated = generate_one(model, tokenizer, messages[ident],
                                             max_input=params['max_input_tokens'], max_new=2048)
                    raw = generated.pop('raw')
                    generated.pop('generation')
                    info.update(generated)
                    status = 'generated'
                except Exception as exc:info['error']=type(exc).__name__+': '+str(exc)
                r=contract.make_run_record(ident,messages[ident],params,raw,identity)
                r.update(status=status,**info)
                envelope = {'run_fingerprint': fp, 'record_sha256': train.canonical(r), 'record': r}
                if status == 'generation_error':
                    errors_dir.mkdir(exist_ok=True)
                    train.write_new(errors_dir / (uuid4().hex + '.json'), envelope)
                    n_errors += 1
                    break
                train.write_new(record_path(out, ident), envelope)
                records[ident] = r
        ordered=[records[q['id']] for q in questions if q['id'] in records]
        healthy=[r for r in ordered if r['status']=='generated' and r.get('truncated') is False and r.get('input_truncated') is False]
        summary={'run_fingerprint':fp,'n_questions':len(questions),'n_recorded':len(ordered),'n_healthy':len(healthy),
          'n_truncated':sum(r.get('truncated') is True for r in ordered),'n_errors':n_errors,
          'n_error_attempts':sum(1 for _ in errors_dir.glob('*.json')),
          'n_missing':len(questions)-len(ordered),'complete':len(healthy)==len(questions),
          'note':'Failures/truncations not scored as zero; semantic review remains external.'}
        # Final exports only once all IDs recorded; partial recovery uses immutable records.
        if len(ordered)==len(questions):
            write_or_verify(out/'runs.json',ordered)
            write_or_verify(out/'reviewable_runs.json',healthy)
            write_or_verify(out/'summary.json',summary)
        return summary
    finally:
        lock.unlink() # only our own lock, in this acquired run directory

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['check','generate'])
    runtime = Path(__file__).resolve().parents[1]
    project = runtime.parents[1]
    p.add_argument('--train-config', type=Path, default=runtime / 'config/train_v4_questions.json')
    p.add_argument('--train-file', type=Path, default=project / '训练集/训练集_v4.json')
    p.add_argument('--test-file', type=Path, default=project / '测试集/测试集_v4.json')
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--kind', required=True, choices=['base','adapter'])
    p.add_argument('--out', required=True)
    p.add_argument('--scores-dir', type=Path)
    p.add_argument('--validation-file', type=Path, default=project / '验证集/验证集_v4.json')
    p.add_argument('--launch-authorization', type=Path)
    args=p.parse_args()
    if args.command=='check':
        cfg,q,msg,out,adapter,b=prepare(args);result={'status':'static_only','n':len(q),'fingerprint':train.canonical(b),'common_generation_fingerprint':contract.generation_fingerprint({**b['common_generation'],'runtime_versions':b['runtime_versions']})}
    else:
        if not args.launch_authorization:p.error('--launch-authorization required')
        result=generate(args)
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
