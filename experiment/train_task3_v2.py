"""Task3 v2 QLoRA: assistant-only CE, system messages, warmup/cosine schedule. --check tokenizes data only; no model load or training."""
import argparse
import collections
import hashlib
import importlib.metadata
import json
import math
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def encode(tok, row, index, max_length):
    messages = row['messages']
    if [m['role'] for m in messages] not in (['user', 'assistant'], ['system', 'user', 'assistant']):
        raise ValueError(f'row {index}: expected optional system, user, assistant messages')
    answer = json.loads(messages[-1]['content'])
    if set(answer) != {'need_retrieval', 'retrieval_targets'} or type(answer['need_retrieval']) is not bool:
        raise ValueError(f'row {index}: invalid answer schema')
    targets = answer['retrieval_targets']
    if not isinstance(targets, list) or not all(isinstance(t, str) and t.strip() for t in targets):
        raise ValueError(f'row {index}: invalid targets')
    if bool(targets) != answer['need_retrieval']:
        raise ValueError(f'row {index}: decision/targets conflict')

    def ids(msgs, generation=False):
        result = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=generation, enable_thinking=False)
        return result['input_ids'] if hasattr(result, 'keys') else result

    content = json.dumps(answer, ensure_ascii=False, separators=(',', ':'))
    full = ids(messages[:-1] + [dict(role='assistant', content=content)])
    prefix = ids(messages[:-1], True)
    if full[:len(prefix)] != prefix:
        raise ValueError(f'row {index}: chat template prefix does not align')
    if len(full) > max_length:
        raise ValueError(f'row {index}: {len(full)} tokens > {max_length}; no silent truncation')
    user_hash = hashlib.sha256(json.dumps(messages[:-1],ensure_ascii=False,sort_keys=True).encode('utf-8')).hexdigest()
    return dict(sample_id=f'row-{index:04d}-{user_hash[:12]}', row=index, user_sha256=user_hash,
                need_retrieval=answer['need_retrieval'], retrieval_targets=targets,
                input_ids=full, target_ids=full[len(prefix):],
                prompt_tokens=len(prefix), sequence_tokens=len(full))


def field_loss(logits, item):
    import torch
    logits = logits[0].float()
    if logits.shape[0] != len(item['target_ids']):
        raise ValueError('answer logits/targets do not align')
    target = torch.tensor(item['target_ids'], device=logits.device)
    ce = torch.nn.functional.cross_entropy(logits, target, reduction='none')
    return ce.mean()



def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--lr', type=float, default=8e-5)
    ap.add_argument('--accum', type=int, default=4)
    ap.add_argument('--max-length', type=int, default=4096)
    ap.add_argument('--warmup-ratio', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--save-every', type=int, default=50)
    args = ap.parse_args()
    if min(args.epochs, args.accum, args.max_length, args.save_every) <= 0 or args.lr <= 0 or not 0 <= args.warmup_ratio < 1:
        ap.error('training parameters must be positive')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    data_bytes = args.data.read_bytes()
    data_hash = hashlib.sha256(data_bytes).hexdigest()
    rows = json.loads(data_bytes.decode('utf-8-sig'))
    if not isinstance(rows, list) or not rows:
        raise ValueError('expected a nonempty list of samples')
    encoded = [encode(tok, r, i, args.max_length) for i, r in enumerate(rows, 1)]
    seen={}
    for item in encoded:
        key=item['user_sha256']; answer=json.dumps([item['need_retrieval'],item['retrieval_targets']],ensure_ascii=False)
        if key in seen and seen[key]!=answer: raise ValueError('conflicting duplicate prompt')
        seen[key]=answer
    print(json.dumps(dict(event='data_checked', samples=len(encoded), labels=dict(collections.Counter(str(x['need_retrieval']) for x in encoded)),
                          max_tokens=max(x['sequence_tokens'] for x in encoded), data_sha256=data_hash), ensure_ascii=False), flush=True)
    if args.check:
        return
    if args.out is None:
        ap.error('--out is required to train')
    args.out.mkdir(parents=True, exist_ok=False)
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
    config = dict(status='loading', created_utc=datetime.now(timezone.utc).isoformat(), samples=len(encoded),
                  parameters={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                  data_sha256=data_hash, script_sha256=sha(__file__),
                  model_config_sha256=sha(args.model/'config.json'),
                  packages={p:importlib.metadata.version(p) for p in ['torch','transformers','peft','bitsandbytes']},
                  loss='mean assistant-answer token CE; prompt masked; no separate decision weighting',
                  lora=dict(rank=8, alpha=16, dropout=0.05), validation='not provided; no split or test evaluation',
                  optimizer='AdamW', lr_schedule='linear warmup then cosine decay', effective_batch=args.accum,
                  saved_states='adapter snapshots only; not optimizer/RNG resume checkpoints')
    write(args.out/'run.json', config)
    (args.out/'train_snapshot.json').write_bytes(data_bytes)
    write(args.out/'samples.json', [{k:v for k,v in x.items() if k not in ['input_ids','target_ids','decision_positions']} for x in encoded])
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('expose exactly one GPU using CUDA_VISIBLE_DEVICES')
        free, total = torch.cuda.mem_get_info(0)
        if free < 20*1024**3:
            raise RuntimeError(f'need at least 20 GiB free GPU memory; currently {free/1024**3:.2f} GiB')
        random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.model, local_files_only=True, dtype=torch.bfloat16,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
            device_map='auto', max_memory={0:'22GiB'}, attn_implementation='sdpa')
        actual_devices={str(p.device) for p in model.parameters()}
        if actual_devices != {'cuda:0'}:
            raise RuntimeError(f'unexpected offload: {actual_devices}')
        model.config.use_cache=False
        for p in model.parameters(): p.requires_grad_(False)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias='none', task_type='CAUSAL_LM',
                    target_modules=r'.*language_model\.layers\.\d+\..*\.(q_proj|v_proj|in_proj_qkv|out_proj)'))
        model.get_input_embeddings().register_forward_hook(lambda module, inputs, output: output.to(torch.bfloat16))
        model.train()
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
        device = model.get_input_embeddings().weight.device
        config.update(status='training', gpu=torch.cuda.get_device_name(0), device_map=getattr(model,'hf_device_map',{'verified_parameter_devices':sorted(actual_devices)}),
                      trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        write(args.out/'run.json', config)
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(str(args.out/'tensorboard'))
        except ImportError:
            writer = None
            print('TensorBoard unavailable; JSONL logging remains enabled.', flush=True)
        total_steps=args.epochs*math.ceil(len(encoded)/args.accum)
        warmup_steps=max(1,round(total_steps*args.warmup_ratio)) if args.warmup_ratio else 0
        def lr_scale(update):
            if update < warmup_steps: return (update+1)/warmup_steps
            progress=(update-warmup_steps)/max(1,total_steps-warmup_steps-1)
            return 0.5*(1+math.cos(math.pi*min(1.,progress)))
        step=0; started=time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        with (args.out/'samples_loss.jsonl').open('w', encoding='utf-8', buffering=1) as sample_log, (args.out/'steps.jsonl').open('w', encoding='utf-8', buffering=1) as step_log:
            for epoch in range(1,args.epochs+1):
                order=encoded.copy(); random.shuffle(order)
                group_logs=[]
                for i,item in enumerate(order):
                    token_ids=item['input_ids'][:-1]
                    batch=dict(input_ids=torch.tensor([token_ids],device=device),
                               attention_mask=torch.ones((1,len(token_ids)),device=device,dtype=torch.long),
                               logits_to_keep=len(item['target_ids']))
                    with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                        output=model(**batch)
                    loss=field_loss(output.logits,item)
                    if not torch.isfinite(loss): raise FloatingPointError(item['sample_id'])
                    group_size=min(args.accum,len(order)-(i//args.accum)*args.accum)
                    (loss/group_size).backward()
                    entry=dict(sample_id=item['sample_id'],row=item['row'],epoch=epoch,sample_in_epoch=i+1,
                               upcoming_step=step+1,need_retrieval=item['need_retrieval'],
                               loss=loss.item(),
                               sequence_tokens=item['sequence_tokens'],answer_tokens=len(item['target_ids']))
                    sample_log.write(json.dumps(entry)+'\n'); group_logs.append(entry)
                    del output,loss,batch
                    if (i+1)%args.accum==0 or i+1==len(order):
                        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                        if not torch.isfinite(norm): raise FloatingPointError('gradient norm')
                        for pg in optimizer.param_groups: pg['lr']=args.lr*lr_scale(step)
                        optimizer.step(); optimizer.zero_grad(set_to_none=True); step+=1
                        log=dict(step=step,epoch=epoch,lr=optimizer.param_groups[0]['lr'],grad_norm=norm.item(),
                                 seconds=round(time.monotonic()-started,2),gpu_peak_gib=torch.cuda.max_memory_allocated()/1024**3)
                        log['loss']=sum(x['loss'] for x in group_logs)/len(group_logs)
                        group_logs=[]
                        step_log.write(json.dumps(log)+'\n'); print(json.dumps(log),flush=True)
                        if writer:
                            for key,value in log.items():
                                if key not in ['step','epoch']: writer.add_scalar(key,value,step)
                        if step%args.save_every==0:
                            dest=args.out/f'adapter-step-{step:04d}'
                            model.save_pretrained(dest); tok.save_pretrained(dest)
        model.save_pretrained(args.out/'adapter-final'); tok.save_pretrained(args.out/'adapter-final')
        if writer: writer.close()
        config.update(status='complete',optimizer_steps=step,seconds=round(time.monotonic()-started,2),adapter_sha256=sha(args.out/'adapter-final'/'adapter_model.safetensors'))
        write(args.out/'run.json',config)
    except BaseException as error:
        config.update(status='failed',error_type=type(error).__name__,error=str(error))
        write(args.out/'run.json',config)
        raise


if __name__=='__main__':
    main()
