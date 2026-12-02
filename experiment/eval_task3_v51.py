"""Run identical batched greedy generation for the base and existing adapter."""
import argparse,hashlib,json,time,sys
from pathlib import Path
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--tests',type=Path,required=True)
    ap.add_argument('--adapter',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--model',required=True)
    a=ap.parse_args()
    data=json.loads(a.tests.read_text(encoding='utf-8'))
    tests=data['tests']
    assert len(tests)==200 and len({t['id'] for t in tests})==200
    assert all(set(t)=={'id','prompt'} for t in tests)
    a.out.mkdir(parents=True,exist_ok=False)
    state=dict(status='loading',samples=200,test_version=data['version'],test_sha256=digest(a.tests),
       script_sha256=digest(__file__),
       model=a.model,adapter=str(a.adapter),adapter_sha256=digest(a.adapter/'adapter_model.safetensors'),
       max_new_tokens=512,do_sample=False,num_beams=1,enable_thinking=False,seed=42,
       batch_size=a.batch_size,reference_status='v5.1_assistant_reviewed_not_user_accepted',
       input_contract='Only prompt is sent to tokenizer/model. No gold/source/evidence metadata.',
       completed={'baseline':0,'finetuned':0},started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    save(a.out/'evaluation.json',state)
    try:
        import torch,transformers,peft
        from transformers import AutoTokenizer,BitsAndBytesConfig,Qwen3_5ForConditionalGeneration
        from peft import PeftModel
        assert torch.cuda.is_available() and torch.cuda.device_count()==1
        state.update(torch_version=torch.__version__,transformers_version=transformers.__version__,
                     peft_version=peft.__version__,device=torch.cuda.get_device_name())
        tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
        tok.padding_side='left'
        if tok.pad_token_id is None:tok.pad_token=tok.eos_token
        model=Qwen3_5ForConditionalGeneration.from_pretrained(a.model,local_files_only=True,dtype=torch.bfloat16,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16),
            device_map='auto',max_memory={0:'22GiB'},attn_implementation='sdpa')
        assert {str(p.device) for p in model.parameters()}=={'cuda:0'}
        for phase in ['baseline','finetuned']:
            if phase=='finetuned':model=PeftModel.from_pretrained(model,a.adapter,is_trainable=False)
            model.eval();model.config.use_cache=True
            torch.manual_seed(42);torch.cuda.manual_seed_all(42)
            rows=[];state.update(status='generating',phase=phase)
            save(a.out/'evaluation.json',state)
            with (a.out/f'{phase}_responses.jsonl').open('w',encoding='utf-8',buffering=1) as handle:
                for start in range(0,len(tests),a.batch_size):
                    cases=tests[start:start+a.batch_size]
                    messages=[[{'role':'user','content':c['prompt']}] for c in cases]
                    batch=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                        enable_thinking=False,padding=True,return_tensors='pt',return_dict=True)
                    batch={k:v.to('cuda:0') for k,v in batch.items()}
                    length=batch['input_ids'].shape[1];began=time.monotonic()
                    with torch.inference_mode():
                        output=model.generate(**batch,max_new_tokens=512,do_sample=False,num_beams=1,
                                              pad_token_id=tok.pad_token_id)
                    seconds=round(time.monotonic()-began,3)
                    eos=model.generation_config.eos_token_id
                    eos={eos} if isinstance(eos,int) else set(eos or [])
                    for c,result in zip(cases,output):
                        ids=result[length:].tolist()
                        for i,token in enumerate(ids):
                            if token in eos:ids=ids[:i+1];break
                        raw=tok.decode(ids,skip_special_tokens=True)
                        row=dict(id=c['id'],phase=phase,prompt_sha256=hashlib.sha256(c['prompt'].encode()).hexdigest(),
                            raw_response=raw,generated_tokens=len(ids),seconds_batch=seconds,
                            batch_ids=[v['id'] for v in cases],seconds_amortized=round(seconds/len(cases),3),
                            hit_token_limit=len(ids)>=512)
                        handle.write(json.dumps(row,ensure_ascii=False)+'\n');rows.append(row)
                    state['completed'][phase]=len(rows)
                    state['last_batch_seconds']=seconds
                    save(a.out/'evaluation.json',state)
                    print(json.dumps(dict(event='batch_complete',phase=phase,completed=len(rows),total=len(tests),
                                         seconds=seconds),ensure_ascii=False),flush=True)
        state.update(status='complete_pending_local_scoring',completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                     peak_cuda_memory_bytes=torch.cuda.max_memory_allocated())
        save(a.out/'evaluation.json',state)
    except BaseException as e:
        state.update(status='failed',error_type=type(e).__name__,error=str(e))
        save(a.out/'evaluation.json',state)
        raise

if __name__=='__main__':main()
