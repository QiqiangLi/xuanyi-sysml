#!/usr/bin/env python3
"""V4 bf16-IO revision, derived from frozen train_v4.py. New run only.
Original failure retained; only frozen embedding/head dtype restored after kbit preparation.
No GPU/import-heavy actions on import/check. Explicit commands:
check -> init -> train-one -> validate -> external semantic gate -> train-one.
Never loops across epochs; each complete epoch pauses. No final test invocation.

Config must explicitly supply the fixed hyperparameters below plus train_file,
validation_file, system_file, model_path, model_files (relative path: SHA256),
output_dir (inside V4 runs/), max_length, max_input_tokens, max_new_tokens,
max_memory, gate_config {question_ids,required_passes}. No default threshold.
Model-files manifest must cover ALL files in model_path, including tokenizer.
The caller must freeze a reviewed validation set; no label-based correctness.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXED = {'bits':8,'dtype':'bfloat16','target_modules':'all-linear','r':8,
 'lora_alpha':16,'lora_dropout':0.05,'lr':8e-5,'accum':4,'seed':42,'max_epochs':40}
CODE_FILES = ('train_v4_bf16_io.py','epoch_semantic_gate_v4.py','epoch_validation_v4.py')

class RunnerError(ValueError): pass

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def canonical(v):
    return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,
        separators=(',',':'),allow_nan=False).encode()).hexdigest()

def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write_new(path,value):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n');f.flush();os.fsync(f.fileno())

def files_manifest(folder):
    folder=Path(folder)
    return {f.relative_to(folder).as_posix():sha(f) for f in sorted(folder.rglob('*')) if f.is_file() and f.name!='checkpoint_manifest.json'}

def check_config(path):
    cfg=read(path)
    for k,v in FIXED.items():
        if type(cfg.get(k)) is not type(v) or cfg[k]!=v: raise RunnerError('explicit fixed setting required: '+k)
    for k in ('train_file','validation_file','system_file','model_path','output_dir'):
        if not isinstance(cfg.get(k),str) or not Path(cfg[k]).is_absolute(): raise RunnerError('absolute path required: '+k)
    out=Path(cfg['output_dir']).resolve()
    if not out.is_relative_to((ROOT/'runs').resolve()) or out==(ROOT/'runs').resolve():
        raise RunnerError('output must be an independent child of V4 runs/')
    for k in ('max_length','max_input_tokens','max_new_tokens'):
        if type(cfg.get(k)) is not int or cfg[k]<1: raise RunnerError('explicit positive '+k)
    if not isinstance(cfg.get('max_memory'),dict) or not cfg['max_memory']: raise RunnerError('explicit max_memory required')
    train=read(cfg['train_file']);validation=read(cfg['validation_file'])
    if not isinstance(train,list) or not train: raise RunnerError('empty training data')
    system=Path(cfg['system_file']).read_text(encoding='utf-8')
    if not system.strip():raise RunnerError('empty system')
    for row in train:
        msgs=row.get('messages',[])
        if [m.get('role') for m in msgs]!=['system','user','assistant'] or msgs[0]['content']!=system:
            raise RunnerError('training roles/system mismatch')
        answer=json.loads(msgs[2]['content'])
        if set(answer)!={'方法','工作','依赖'}:raise RunnerError('invalid training answer')
    tasks=validation.get('items') if isinstance(validation,dict) else validation
    gate=cfg.get('gate_config',{});ids=gate.get('question_ids')
    if not isinstance(ids,list) or not ids or len(set(ids))!=len(ids) or any(not isinstance(i,str) for i in ids):raise RunnerError('explicit gate IDs required')
    if type(gate.get('required_passes')) is not int or gate['required_passes']!=4 or len(ids)!=4:raise RunnerError('gate requires all explicitly approved questions')
    if gate.get('validation_sha256') is not None and gate['validation_sha256']!=sha(cfg['validation_file']):raise RunnerError('gate validation hash mismatch')
    if gate.get('max_training_epochs',40)!=40 or gate.get('work_dependency_scores_affect_stop',False) is not False:raise RunnerError('gate policy mismatch')
    if not isinstance(tasks,list) or [q.get('id') for q in tasks]!=ids:raise RunnerError('validation must exactly match gate IDs/order')
    prompts=[q.get('prompt') for q in tasks]
    if any(not isinstance(q,str) or not q.strip() for q in prompts) or len(set(prompts))!=len(prompts):raise RunnerError('bad validation prompts')
    if set(prompts)&{x['messages'][1]['content'] for x in train}:raise RunnerError('exact training/validation overlap')
    model=Path(cfg['model_path']).resolve();mf=cfg.get('model_files')
    if not model.is_dir() or not isinstance(mf,dict) or not mf:raise RunnerError('explicit base model manifest required')
    actual={f.relative_to(model).as_posix() for f in model.rglob('*') if f.is_file()}
    if actual!=set(mf):raise RunnerError('model file inventory changed/incomplete')
    for rel,h in mf.items():
        f=(model/rel).resolve()
        if not f.is_relative_to(model) or sha(f)!=h:raise RunnerError('model hash changed: '+rel)
    return cfg,train,tasks,system

def binding(path,cfg):
    return {'config_sha256':sha(path),'config':cfg,
        'inputs':{k:sha(cfg[k]) for k in ('train_file','validation_file','system_file')},
        'code':{n:sha(Path(__file__).parent/n) for n in CODE_FILES}}

def initialize(path):
    cfg,_,_,_=check_config(path);b=binding(path,cfg);out=Path(cfg['output_dir'])
    out.mkdir(parents=True,exist_ok=False)
    write_new(out/'run_manifest.json',{'binding':b,'run_fingerprint':canonical(b),'origin':'V3 hand-written AdamW; V4 full-state epoch staging'})
    return {'status':'initialized_only_no_gpu','run_fingerprint':canonical(b)}

def frozen(path):
    cfg,rows,tasks,system=check_config(path);out=Path(cfg['output_dir'])
    manifest=read(out/'run_manifest.json');b=binding(path,cfg)
    if manifest.get('binding')!=b or manifest.get('run_fingerprint')!=canonical(b):raise RunnerError('frozen input/config/code changed')
    return cfg,rows,tasks,system,manifest['run_fingerprint']

def checkpoint(cfg,epoch):return Path(cfg['output_dir'])/('epoch_%03d'%epoch)/'checkpoint'

def verify_checkpoint(cfg,epoch,fingerprint):
    ck=checkpoint(cfg,epoch);m=read(ck/'checkpoint_manifest.json')
    if m.get('epoch')!=epoch or m.get('run_fingerprint')!=fingerprint or files_manifest(ck)!=m.get('files'):raise RunnerError('incomplete/changed checkpoint')
    if 'training_state.pt' not in m['files'] or 'adapter_config.json' not in m['files']:raise RunnerError('missing optimizer/RNG or adapter')
    return ck

def authorize(path,cfg,epoch):
    # Receipt is supplied by coordinator after user approval; never auto-created.
    a=read(path)
    if a.get('allow_gpu') is not True or a.get('config_sha256')!=canonical(cfg) or epoch not in a.get('epochs',[]):
        raise RunnerError('missing matching explicit GPU launch receipt')
    if int(os.environ.get('WORLD_SIZE','1'))!=1:raise RunnerError('single process only')

def check_previous(cfg,epoch,fingerprint,reviews_path):
    if epoch==1:return None
    ck=verify_checkpoint(cfg,epoch-1,fingerprint)
    answers_path=Path(cfg['output_dir'])/('epoch_%03d'%(epoch-1))/'validation'/'answers.json'
    answers=read(answers_path)
    if answers.get('epoch')!=epoch-1 or answers.get('run_fingerprint')!=fingerprint or answers.get('checkpoint_manifest_sha256')!=sha(ck/'checkpoint_manifest.json'):raise RunnerError('previous validation/checkpoint mismatch')
    spec=read(cfg['validation_file']);tasks=spec['items'] if isinstance(spec,dict) else spec
    system=Path(cfg['system_file']).read_text(encoding='utf-8')
    expected={q['id']:[{'role':'system','content':system},{'role':'user','content':q['prompt']}] for q in tasks}
    if len(answers.get('answers',[]))!=len(expected) or any(r.get('id') not in expected or r.get('messages')!=expected[r['id']] for r in answers.get('answers',[])):raise RunnerError('validation answers use wrong frozen input')
    if not reviews_path:raise RunnerError('external semantic reviews required before next epoch')
    from epoch_semantic_gate_v4 import decide_gate
    result=decide_gate(answers,read(reviews_path),cfg['gate_config'],sha(answers_path))
    if result.get('status')!='not_met' or result.get('action')!='continue':raise RunnerError('gate did not authorize continuation: '+str(result))
    return ck

def versions():
    return {n:importlib.metadata.version(n) for n in ('torch','transformers','peft','bitsandbytes','numpy')}

def restore_frozen_vocab_bf16(model, torch_module=None):
    if torch_module is None:
        import torch as torch_module
    torch=torch_module
    if not any(getattr(model, flag, False) for flag in ('is_loaded_in_4bit', 'is_loaded_in_8bit')):
        raise ValueError('expected a k-bit base model')
    norm_ids={id(p) for m in model.modules() if 'norm' in type(m).__name__.lower()
              for p in m.parameters(recurse=False)}
    seen=set();report=[]
    for role, getter in [('input_embeddings',model.get_input_embeddings),
                         ('output_embeddings',model.get_output_embeddings)]:
        module=getter()
        if module is None:raise ValueError('missing '+role)
        weight=getattr(module,'weight',None)
        if weight is None:raise ValueError('missing weight: '+role)
        if id(weight) in seen:
            report.append({'role':role,'shared_weight':True});continue
        seen.add(id(weight))
        if id(weight) in norm_ids:raise ValueError('unexpected shared norm/vocabulary parameter')
        if type(weight) is not torch.nn.Parameter:
            raise ValueError('refuse quantized/wrapped weight class: '+type(weight).__name__)
        if weight.requires_grad:raise ValueError('call before LoRA: base vocabulary weight must be frozen')
        if weight.dtype not in (torch.float32,torch.bfloat16):raise ValueError('unexpected vocabulary dtype')
        before=str(weight.dtype);count=weight.numel()
        if weight.dtype==torch.float32:
            # Preserve Parameter identity and aliases. Potential transient BF16
            # allocation needs headroom; never catch OOM and continue half-fixed.
            weight.data=weight.data.to(dtype=torch.bfloat16)
        if weight.dtype!=torch.bfloat16 or weight.requires_grad:raise ValueError('vocabulary cast postcondition failed')
        report.append({'role':role,'before':before,'after':str(weight.dtype),
            'numel':count,'device':str(weight.device),'estimated_resident_bytes_saved':count*2 if before==str(torch.float32) else 0})
    return report


def dtype_audit(model):
    def info(p):
        return {'dtype':str(p.dtype),'shape':list(p.shape),'device':str(p.device),'requires_grad':bool(p.requires_grad),'class':type(p).__name__}
    emb=model.get_input_embeddings().weight;head=model.get_output_embeddings().weight
    norms={name:info(p) for module_name,module in model.named_modules() if 'norm' in type(module).__name__.lower() for key,p in module.named_parameters(recurse=False) for name in [module_name+'.'+key]}
    return {'input_embeddings':info(emb),'output_embeddings':info(head),'tied_weight':emb is head,'norms':norms}


def load_base(cfg):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
    tokenizer=AutoTokenizer.from_pretrained(cfg['model_path'],local_files_only=True,trust_remote_code=False)
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    memory={int(k) if str(k).isdigit() else k:v for k,v in cfg['max_memory'].items()}
    if cfg['bits'] == 4:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                   bnb_4bit_compute_dtype=torch.bfloat16)
    elif cfg['bits'] == 8:
        quant = BitsAndBytesConfig(load_in_8bit=True)
    else:
        raise ValueError('unsupported quantization width')
    model=AutoModelForCausalLM.from_pretrained(cfg['model_path'],local_files_only=True,trust_remote_code=False,
        quantization_config=quant,torch_dtype=torch.bfloat16,device_map='auto',max_memory=memory)
    if not getattr(model, f"is_loaded_in_{cfg['bits']}bit", False):
        raise RunnerError('loaded model quantization differs from config')
    return model, tokenizer


def load_model(cfg,adapter=None,training=False):
    import torch
    from peft import LoraConfig,get_peft_model,PeftModel,prepare_model_for_kbit_training
    model, tokenizer = load_base(cfg)
    if training:
        model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True)
        before=dtype_audit(model)
        changes=restore_frozen_vocab_bf16(model,torch)
        after=dtype_audit(model)
        if before['norms']!=after['norms']:raise RunnerError('repair changed normalization parameters')
        io_audit={'before':before,'after':after,'changes':changes,'policy':'only frozen ordinary input/output vocabulary weight fp32->bf16; norms unchanged; quantized weights unchanged'}
        model.config.use_cache=False
    if adapter:
        model=PeftModel.from_pretrained(model,str(adapter),is_trainable=training,local_files_only=True)
    elif training:
        model=get_peft_model(model,LoraConfig(r=cfg['r'],lora_alpha=cfg['lora_alpha'],lora_dropout=cfg['lora_dropout'],bias='none',task_type='CAUSAL_LM',target_modules=cfg['target_modules']))
    else:raise RunnerError('validation requires saved adapter')
    if training:model._v4_io_dtype_audit=io_audit
    return model,tokenizer

def token_ids(tokenizer,messages,generation):
    ids=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=generation,enable_thinking=False)
    if hasattr(ids,'keys'):ids=ids['input_ids']
    if hasattr(ids,'tolist'):ids=ids.tolist()
    if ids and isinstance(ids[0],list):ids=ids[0]
    if not ids or any(type(i) is not int for i in ids):raise RunnerError('invalid tokens')
    return ids

def accumulation_divisor(index,total,accum):
    if not 1<=index<=total or accum<1:raise RunnerError('invalid accumulation index')
    return min(accum,total-((index-1)//accum)*accum)

def train_one(args):
    cfg,rows,_,_,fp=frozen(args.config);epoch=args.epoch
    if not 1<=epoch<=cfg['max_epochs']:raise RunnerError('epoch outside cap')
    authorize(args.launch_authorization,cfg,epoch)
    previous=check_previous(cfg,epoch,fp,args.reviews)
    epoch_dir=Path(cfg['output_dir'])/('epoch_%03d'%epoch)
    epoch_dir.mkdir(exist_ok=False) # failed attempts remain and block accidental overwrite
    write_new(epoch_dir/'attempt.json',{'epoch':epoch,'run_fingerprint':fp,'status':'training_attempt','previous_checkpoint':str(previous) if previous else None})
    import torch
    import numpy as np
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RunnerError('CUDA bf16 required')
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    model,tokenizer=load_model(cfg,previous,True);model.train()
    write_new(epoch_dir/'io_dtype_audit.json',model._v4_io_dtype_audit)
    named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    if not named or any('lora_' not in n for n,p in named):raise RunnerError('unexpected trainable base parameters')
    optimizer=torch.optim.AdamW([p for n,p in named],lr=cfg['lr'])
    ver=versions();steps=0
    if previous:
        # Only our own hash-verified checkpoint is loaded. Never load foreign pickle.
        state=torch.load(previous/'training_state.pt',map_location='cpu',weights_only=False)
        if state['epoch']!=epoch-1 or state['run_fingerprint']!=fp or state['versions']!=ver or state['trainable_names']!=[n for n,p in named]:raise RunnerError('resume state/environment mismatch')
        optimizer.load_state_dict(state['optimizer'])
        for param,st in optimizer.state.items():
            for k,v in st.items():
                if torch.is_tensor(v) and k!='step':st[k]=v.to(param.device)
        random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng'])
        if len(state['cuda_rng'])!=torch.cuda.device_count():raise RunnerError('CUDA device count changed')
        torch.cuda.set_rng_state_all(state['cuda_rng']);steps=state['optimizer_steps']
    device=model.get_input_embeddings().weight.device
    ordered=list(rows);random.Random(cfg['seed']+epoch).shuffle(ordered)
    optimizer.zero_grad(set_to_none=True)
    with (epoch_dir/'progress.jsonl').open('x',encoding='utf-8') as log:
        for index,row in enumerate(ordered,1):
            prefix=token_ids(tokenizer,row['messages'][:2],True);full=token_ids(tokenizer,row['messages'],False)
            if full[:len(prefix)]!=prefix or len(full)<=len(prefix):raise RunnerError('assistant prefix/supervision mismatch')
            if len(full)>cfg['max_length']:raise RunnerError('overlength training sample: '+row['id'])
            ids=torch.tensor([full],device=device);labels=ids.clone();labels[:,:len(prefix)]=-100
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):loss=model(input_ids=ids,attention_mask=torch.ones_like(ids),labels=labels).loss
            if not torch.isfinite(loss):raise FloatingPointError(row['id'])
            (loss/accumulation_divisor(index,len(ordered),cfg['accum'])).backward()
            if index%cfg['accum']==0 or index==len(ordered):
                torch.nn.utils.clip_grad_norm_([p for n,p in named],1.0);optimizer.step();optimizer.zero_grad(set_to_none=True);steps+=1
            log.write(json.dumps({'epoch':epoch,'example':index,'id':row['id'],'loss':float(loss.detach().cpu())},ensure_ascii=False)+'\n');log.flush()
            del loss,ids,labels
    ck=checkpoint(cfg,epoch);ck.mkdir(exist_ok=False)
    model.save_pretrained(ck);tokenizer.save_pretrained(ck)
    torch.save({'epoch':epoch,'run_fingerprint':fp,'optimizer':optimizer.state_dict(),'optimizer_steps':steps,
      'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
      'cuda_rng':torch.cuda.get_rng_state_all(),'versions':ver,'trainable_names':[n for n,p in named]},ck/'training_state.pt')
    write_new(ck/'actual_lora_modules.json',list(model.targeted_module_names))
    write_new(ck/'checkpoint_manifest.json',{'epoch':epoch,'run_fingerprint':fp,'files':files_manifest(ck)})
    write_new(epoch_dir/'training_complete.json',{'epoch':epoch,'run_fingerprint':fp,'status':'paused_for_validation','optimizer_steps':steps,'no_scheduler':'constant lr, matching V3','no_auto_next_epoch':True})
    return {'status':'paused_for_validation','epoch':epoch,'checkpoint':str(ck)}

def validate_epoch(args):
    cfg,_,tasks,system,fp=frozen(args.config);epoch=args.epoch
    authorize(args.launch_authorization,cfg,epoch);ck=verify_checkpoint(cfg,epoch,fp)
    out=Path(cfg['output_dir'])/('epoch_%03d'%epoch)/'validation';out.mkdir(exist_ok=False)
    import torch
    model,tokenizer=load_model(cfg,ck,False);model.eval();model.config.use_cache=True
    records=[];device=model.get_input_embeddings().weight.device
    for i,q in enumerate(tasks,1):
        messages=[{'role':'system','content':system},{'role':'user','content':q['prompt']}]
        record={'id':q['id'],'messages':messages,'status':'generation_error','raw':'','input_truncated':False,'truncated':False}
        try:
            ids=token_ids(tokenizer,messages,True)
            if len(ids)>cfg['max_input_tokens']:raise RunnerError('validation input too long')
            x=torch.tensor([ids],device=device)
            with torch.inference_mode():y=model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,num_beams=1,max_new_tokens=cfg['max_new_tokens'],use_cache=True,pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
            tail=y[0,len(ids):].tolist();eos=tokenizer.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
            record.update(raw=tokenizer.decode(tail,skip_special_tokens=True),status='generated',input_tokens=len(ids),output_tokens=len(tail),truncated=len(tail)>=cfg['max_new_tokens'] and (not tail or tail[-1] not in eos))
        except Exception as exc:record['error']=type(exc).__name__+': '+str(exc)
        write_new(out/('answer_%03d.json'%i),record);records.append(record)
    payload={'epoch':epoch,'run_fingerprint':fp,'checkpoint_manifest_sha256':sha(ck/'checkpoint_manifest.json'),'answers':records}
    write_new(out/'answers.json',payload)
    return {'status':'paused_for_external_semantic_review','answers_path':str(out/'answers.json'),'answers_sha256':sha(out/'answers.json')}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['check','init','train-one','validate'])
    parser.add_argument('--config',required=True)
    parser.add_argument('--epoch',type=int)
    parser.add_argument('--reviews')
    parser.add_argument('--launch-authorization')
    args=parser.parse_args()
    if args.command=='check':
        cfg,rows,tasks,_=check_config(args.config);result={'status':'static_only','train_rows':len(rows),'validation_rows':len(tasks),'config_binding_sha256':canonical(cfg)}
    elif args.command=='init':result=initialize(args.config)
    else:
        if args.epoch is None or not args.launch_authorization:parser.error('--epoch and --launch-authorization required')
        result=train_one(args) if args.command=='train-one' else validate_epoch(args)
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
