#!/usr/bin/env python3
"""Serial, resumable V4 formal generation. No model is loaded by check/import.
Use --kind base|adapter with identical --train-config and --test-file.
Adapter requires a hash-verified saved epoch and externally reviewed passed gate.
One immutable record per ID, raw text preserved. runs.json is directly consumable
by evaluation_contract_v4; failed generations stay in records/ and summary counts.
No accept_methods/references/source metadata is passed to model.
"""
import argparse
import json
import os
from pathlib import Path
import train_v4_bf16_io as train
import evaluation_contract_v4 as contract
from epoch_semantic_gate_v4 import decide_gate

ROOT=Path(__file__).resolve().parents[1]

def tokenizer_manifest(cfg):
    keys=('tokenizer','vocab','merges','special_tokens','added_tokens','chat_template')
    selected={k:v for k,v in cfg['model_files'].items() if any(s in Path(k).name for s in keys)}
    if not selected:raise ValueError('tokenizer/template files absent from frozen manifest')
    return selected

def validate_selection(cfg,epoch,fp,reviews):
    ck=train.verify_checkpoint(cfg,epoch,fp)
    ap=ck.parent/'validation'/'answers.json';answers=train.read(ap)
    spec=train.read(cfg['validation_file']);items=spec['items'] if isinstance(spec,dict) else spec
    system=Path(cfg['system_file']).read_text(encoding='utf-8')
    expected={q['id']:[{'role':'system','content':system},{'role':'user','content':q['prompt']}] for q in items}
    if (answers.get('epoch')!=epoch or answers.get('run_fingerprint')!=fp or
        answers.get('checkpoint_manifest_sha256')!=train.sha(ck/'checkpoint_manifest.json') or
        len(answers.get('answers',[]))!=len(expected) or
        any(r.get('id') not in expected or r.get('messages')!=expected[r['id']] for r in answers.get('answers',[]))):
        raise ValueError('selected checkpoint validation provenance mismatch')
    result=decide_gate(answers,train.read(reviews),cfg['gate_config'],train.sha(ap))
    if result.get('status')!='passed' or result.get('action')!='stop':raise ValueError('adapter not eligible: semantic gate has not passed')
    return ck,{'answers_sha256':train.sha(ap),'reviews_sha256':train.sha(reviews),'gate_config':cfg['gate_config']}

def prepare(args):
    cfg,_,_,system,fp=train.frozen(args.train_config)
    questions=train.read(args.test_file);messages=contract.build_test_messages(system,questions)
    if not questions:raise ValueError('empty formal test')
    out=Path(args.out).resolve()
    if not out.is_relative_to((ROOT/'generation').resolve()) or out==(ROOT/'generation').resolve():
        raise ValueError('out must be independent V4 generation/ child')
    if args.kind=='adapter':
        if not args.selected_epoch or not args.reviews:raise ValueError('adapter needs selected epoch and external reviews')
        adapter,selection=validate_selection(cfg,args.selected_epoch,fp,args.reviews)
        identity={'kind':'adapter','checkpoint':str(adapter),'checkpoint_manifest_sha256':train.sha(adapter/'checkpoint_manifest.json'),'selection':selection}
    else:
        adapter=None;identity={'kind':'base','base_manifest_sha256':train.canonical(cfg['model_files'])}
    # Actual generation flags are fixed, not implicit CLI defaults.
    common={'bits':8,'dtype':'bfloat16','do_sample':False,'num_beams':1,
      'enable_thinking':False,'max_new_tokens':2048,'max_input_tokens':cfg['max_input_tokens'],
      'device_map':'auto','max_memory':cfg['max_memory'],
      'base_manifest_sha256':train.canonical(cfg['model_files']),
      'tokenizer_files_sha256':train.canonical(tokenizer_manifest(cfg)),
      'system_sha256':train.sha(cfg['system_file'])}
    if cfg['max_new_tokens']!=2048:raise ValueError('formal max_new_tokens must be 2048')
    binding={'training_run_fingerprint':fp,'test_file_sha256':train.sha(args.test_file),
      'messages':messages,'common_generation':common,'model_identity':identity,
      'tool_hashes':{n:train.sha(Path(__file__).with_name(n)) for n in ('generate_v4_bf16_io.py','evaluation_contract_v4.py')},
      'runtime_versions':train.versions()}
    return cfg,questions,messages,out,adapter,binding

def reserve(out,binding):
    expected={'fingerprint':train.canonical(binding),'binding':binding}
    if out.exists():
        if not (out/'manifest.json').is_file() or train.read(out/'manifest.json')!=expected:
            raise ValueError('existing generation directory has different/incomplete fingerprint')
    else:
        out.mkdir(parents=True,exist_ok=False);train.write_new(out/'manifest.json',expected)
    (out/'records').mkdir(exist_ok=True)
    return expected['fingerprint']

def record_path(out,ident):return out/'records'/(train.canonical(ident)+'.json')

def verified_records(out,fp,messages,params,identity):
    results={}
    known={record_path(out,i).name:i for i in messages}
    for path in (out/'records').glob('*.json'):
        if path.name not in known:raise ValueError('foreign record in run: '+path.name)
        envelope=train.read(path);r=envelope.get('record')
        if envelope.get('run_fingerprint')!=fp or train.canonical(r)!=envelope.get('record_sha256'):raise ValueError('record fingerprint/tamper mismatch')
        ident=known[path.name]
        if r.get('id')!=ident or r.get('messages')!=messages[ident] or r.get('generation_params')!=params or r.get('model_identity')!=identity:
            raise ValueError('record input/config/identity mismatch')
        contract.validate_run(r)
        if r.get('status') not in ('generated','generation_error'):raise ValueError('unknown record status')
        results[ident]=r
    return results

def load_models(cfg,adapter):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
    tokenizer=AutoTokenizer.from_pretrained(cfg['model_path'],local_files_only=True,trust_remote_code=False)
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    memory={int(k) if str(k).isdigit() else k:v for k,v in cfg['max_memory'].items()}
    model=AutoModelForCausalLM.from_pretrained(cfg['model_path'],local_files_only=True,trust_remote_code=False,
      quantization_config=BitsAndBytesConfig(load_in_8bit=True),torch_dtype=torch.bfloat16,device_map='auto',max_memory=memory)
    if adapter:
        from peft import PeftModel
        model=PeftModel.from_pretrained(model,str(adapter),is_trainable=False,local_files_only=True)
    model.eval();model.config.use_cache=True
    return model,tokenizer

def write_or_verify(path,value):
    if path.exists():
        if train.read(path)!=value:raise ValueError('refuse overwrite incompatible final artifact: '+str(path))
    else:train.write_new(path,value)

def generate(args):
    cfg,questions,messages,out,adapter,binding=prepare(args)
    train.authorize(args.launch_authorization,cfg,args.selected_epoch or 1)
    fp=reserve(out,binding)
    # Exclusive per-run process lock. Crashed process leaves lock for coordinator
    # inspection; never silently delete a lock or launch a concurrent duplicate.
    lock=out/'active.lock'
    with lock.open('x',encoding='utf-8') as f:f.write(str(os.getpid()))
    try:
        params={**binding['common_generation'],'runtime_versions':binding['runtime_versions']}
        identity=binding['model_identity'];records=verified_records(out,fp,messages,params,identity)
        pending=[q for q in questions if q['id'] not in records]
        if pending:
            import torch
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise ValueError('CUDA bf16 required')
            model,tokenizer=load_models(cfg,adapter)
            device=model.get_input_embeddings().weight.device
            for q in pending:
                ident=q['id'];raw='';status='generation_error';info={'input_truncated':False,'truncated':False}
                try:
                    ids=train.token_ids(tokenizer,messages[ident],True)
                    if len(ids)>params['max_input_tokens']:raise ValueError('input over limit; never truncate')
                    x=torch.tensor([ids],device=device)
                    with torch.inference_mode():
                        y=model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,num_beams=1,
                          max_new_tokens=2048,use_cache=True,pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
                    tail=y[0,len(ids):].tolist();raw=tokenizer.decode(tail,skip_special_tokens=True)
                    eos=tokenizer.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
                    info.update(input_tokens=len(ids),output_tokens=len(tail),truncated=len(tail)>=2048 and (not tail or tail[-1] not in eos))
                    status='generated';del x,y
                except Exception as exc:info['error']=type(exc).__name__+': '+str(exc)
                r=contract.make_run_record(ident,messages[ident],params,raw,identity)
                r.update(status=status,**info)
                train.write_new(record_path(out,ident),{'run_fingerprint':fp,'record_sha256':train.canonical(r),'record':r});records[ident]=r
                if status=='generation_error':break # preserve partial run; do not hide GPU failures
        ordered=[records[q['id']] for q in questions if q['id'] in records]
        healthy=[r for r in ordered if r['status']=='generated' and r.get('truncated') is False and r.get('input_truncated') is False]
        summary={'run_fingerprint':fp,'n_questions':len(questions),'n_recorded':len(ordered),'n_healthy':len(healthy),
          'n_truncated':sum(r.get('truncated') is True for r in ordered),'n_errors':sum(r['status']=='generation_error' for r in ordered),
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
    p.add_argument('command',choices=['check','generate']);p.add_argument('--train-config',required=True)
    p.add_argument('--test-file',required=True);p.add_argument('--kind',required=True,choices=['base','adapter'])
    p.add_argument('--out',required=True);p.add_argument('--selected-epoch',type=int);p.add_argument('--reviews');p.add_argument('--launch-authorization')
    args=p.parse_args()
    if args.command=='check':
        cfg,q,msg,out,adapter,b=prepare(args);result={'status':'static_only','n':len(q),'fingerprint':train.canonical(b),'common_generation_fingerprint':contract.generation_fingerprint({**b['common_generation'],'runtime_versions':b['runtime_versions']})}
    else:
        if not args.launch_authorization:p.error('--launch-authorization required')
        result=generate(args)
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
