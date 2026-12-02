"""Offline-safe V4 epoch diagnostics. Import does not load torch/transformers.
No training callback, model loading, uploads, or implicit final-test execution.
Only explicit calls to generate_one import torch. run_epoch accepts a fake callable.
"""
import json
import re
import hashlib
import random
from pathlib import Path
from contextlib import contextmanager
METHODS = ('OOSEM','SYSMOD','Arcadia','OPM','PBSE','JPL State Analysis','RePoSyD')
NAME_PATTERN = re.compile(r'(?<![A-Za-z0-9_])(?:' + '|'.join(re.escape(x) for x in METHODS) + r')(?![A-Za-z0-9_])')
def inspect_method(raw):
    """Read only an unambiguous top-level method string, even if later JSON fails.
    A scanner walks JSON root key/value positions. Never search string contents
    or nested work items for a method field. Never repair a failed JSON object.
    """
    decoder=json.JSONDecoder();text=raw.lstrip();found=[];structural_error=None
    try:
        parsed=json.loads(raw)
        structural_valid=isinstance(parsed,dict)
    except (ValueError,TypeError):structural_valid=False
    # Permit a plain JSON code fence solely as transport, with provenance kept.
    if text.startswith('```'):
        lines=text.splitlines()
        if lines[0].strip() in ('```','```json'):
            text='\n'.join(lines[1:]);text=text.rsplit('```',1)[0] if text.rstrip().endswith('```') else text
    pos=0
    def skip(i):
        while i<len(text) and text[i].isspace():i+=1
        return i
    pos=skip(pos)
    if pos>=len(text) or text[pos]!='{':
        return dict(method_text=None,matches=[],name_pass=False,extraction='no_root_object',json_valid=structural_valid)
    pos+=1
    try:
        while True:
            pos=skip(pos)
            if pos>=len(text):break
            if text[pos]=='}':break
            key,pos=decoder.raw_decode(text,pos);pos=skip(pos)
            if not isinstance(key,str) or pos>=len(text) or text[pos]!=':':raise ValueError('invalid_root_key')
            pos=skip(pos+1);value,pos=decoder.raw_decode(text,pos)
            if key=='方法':found.append(value)
            pos=skip(pos)
            if pos>=len(text) or text[pos]=='}':break
            if text[pos]!=',':raise ValueError('invalid_root_separator')
            pos+=1
    except ValueError as exc:structural_error=str(exc)
    method=found[0] if len(found)==1 and isinstance(found[0],str) else None
    # Later malformed work content is not a naming failure. If unreadable tail
    # visibly contains another root-looking method field, refuse ambiguity.
    ambiguous_tail=structural_error is not None and re.search(r'"方法"\s*:',text[pos:]) is not None
    matches=sorted(set(NAME_PATTERN.findall(method))) if method is not None else []
    return dict(method_text=method,matches=matches,name_pass=len(matches)==1 and not ambiguous_tail,
                json_valid=structural_valid,extraction='root_field_scan',root_method_fields_seen=len(found),
                parse_error=structural_error,ambiguous_tail=bool(ambiguous_tail))

@contextmanager
def preserve_generation_state(model, torch):
    # Preserve per-module flags rather than model.train() flattening mixed modes.
    modes=[(m,m.training) for m in model.modules()]
    caches=[]
    for obj in (getattr(model,'config',None),getattr(model,'generation_config',None)):
        if obj is not None and hasattr(obj,'use_cache'):caches.append((obj,obj.use_cache))
    try:
        import numpy as np
        numpy_rng=np.random.get_state()
    except ImportError:
        np=None; numpy_rng=None
    py_rng=random.getstate();cpu_rng=torch.get_rng_state()
    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    checkpoint_flags=[(m,m.gradient_checkpointing) for m in model.modules() if hasattr(m,'gradient_checkpointing')]
    # requires_grad and .grad are not changed; inference_mode disables graph building.
    try:
        model.eval()
        for m,_ in checkpoint_flags:m.gradient_checkpointing=False
        for obj,_ in caches:obj.use_cache=True
        with torch.inference_mode():yield
    finally:
        for m,flag in modes:m.training=flag
        for obj,flag in caches:obj.use_cache=flag
        for m,flag in checkpoint_flags:m.gradient_checkpointing=flag
        random.setstate(py_rng);torch.set_rng_state(cpu_rng)
        if np is not None:np.random.set_state(numpy_rng)
        if cuda_rng is not None:torch.cuda.set_rng_state_all(cuda_rng)

def generate_one(model, tokenizer, messages, max_input=4096, max_new=2048):
    import torch
    ids=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False)
    if hasattr(ids,'keys'):ids=ids['input_ids']
    if hasattr(ids,'tolist'):ids=ids.tolist()
    if len(ids)==1 and isinstance(ids[0],list):ids=ids[0]
    if not ids or any(type(x)is not int for x in ids):raise ValueError('invalid_chat_tokens')
    if len(ids)>max_input:raise ValueError('dev_input_too_long_no_truncation')
    device=model.get_input_embeddings().weight.device
    input_ids=torch.tensor([ids],dtype=torch.long,device=device)
    with preserve_generation_state(model,torch):
        output=model.generate(input_ids=input_ids,attention_mask=torch.ones_like(input_ids),
            do_sample=False,num_beams=1,max_new_tokens=max_new,use_cache=True,
            pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
        tail=output[0,len(ids):].tolist()
    raw=tokenizer.decode(tail,skip_special_tokens=True)
    eos=tokenizer.eos_token_id
    eos_ids=set(eos if isinstance(eos,(list,tuple)) else [eos])
    return {'raw':raw,'input_tokens':len(ids),'output_tokens':len(tail),
            'input_truncated':False,
            'truncated':len(tail)>=max_new and (not tail or tail[-1] not in eos_ids),
            'generation':{'do_sample':False,'num_beams':1,'max_input_tokens':max_input,'max_new_tokens':max_new,'enable_thinking':False}}

def canonical(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def write_new(path, value):
    # No replace/update of another invocation's files, including failed attempts.
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
        handle.flush()


def load_validation(path):
    spec = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    items = spec['items']
    roles = [item['validation_role'] for item in items]
    if len(items) != 6 or roles.count('name_legality') != 3 or roles.count('method_suitability') != 3:
        raise ValueError('requires_exactly_3_name_plus_3_suitability')
    if len({item['id'] for item in items}) != 6:
        raise ValueError('duplicate_validation_id')
    for item in items:
        if not isinstance(item.get('prompt'), str) or not item['prompt'].strip():
            raise ValueError('empty_prompt')
        if item.get('evaluation', {}).get('affects_stop') != (item['validation_role'] == 'name_legality'):
            raise ValueError('role_stop_policy_mismatch')
    return spec


def run_epoch(validation_path, system, epoch, output_root, generator, run_context):
    """generator(messages)->dict(raw,input_tokens,output_tokens,input_truncated,truncated).

    Reserve a new epoch directory. Each attempt is persisted once, including errors.
    All six are attempted even if a name already fails. Any generation/length error
    makes the epoch inconclusive (never a successful early stop). Suitability is
    exported pending human/independent review; it never changes the stop criterion.
    Epoch cap/system choice is deliberately a caller decision, not inherited V3 data.
    No resume or overwrite: recovery must use a new output_root with a provenance note.
    """
    if type(epoch) is not int or epoch < 1:
        raise ValueError('epoch_must_be_positive_integer')
    if not isinstance(system, str) or not system.strip():
        raise ValueError('explicit_system_required')
    if not isinstance(run_context, dict) or not run_context:
        raise ValueError('explicit_model_checkpoint_context_required')
    spec = load_validation(validation_path)
    epoch_dir = Path(output_root) / ('epoch_%03d' % epoch)
    epoch_dir.parent.mkdir(parents=True, exist_ok=True)
    epoch_dir.mkdir(exist_ok=False)
    manifest = dict(epoch=epoch, system=system, validation_sha256=hashlib.sha256(
        Path(validation_path).read_bytes()).hexdigest(), validation_version=spec.get('version'),
        run_context=run_context, tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        stop_policy='all_6_generation_attempts_complete_and_original_name_3_of_3',
        semantic_suitability_evaluated=False)
    write_new(epoch_dir / 'manifest.json', manifest)
    answers = []
    reviews = []
    for index, task in enumerate(spec['items'], 1):
        messages = [dict(role='system', content=system), dict(role='user', content=task['prompt'])]
        record = dict(id=task['id'], role=task['validation_role'], messages=messages,
                      input_sha256=canonical(messages), status='pending', name_pass=False)
        result = None
        try:
            result = generator(messages)
            # Save unaltered returned dictionary, including raw text on contract failure.
            record['generation_result'] = result
            if not isinstance(result, dict) or not isinstance(result.get('raw'), str):
                raise ValueError('invalid_generator_result')
            record['raw'] = result['raw']
            record['raw_sha256'] = hashlib.sha256(result['raw'].encode('utf-8')).hexdigest()
            if result.get('input_truncated') is not False or result.get('truncated') is not False:
                raise ValueError('truncated_or_missing_truncation_evidence')
            if any(type(result.get(key)) is not int or result[key] < 0
                   for key in ('input_tokens', 'output_tokens')) or result['input_tokens'] == 0 or result['output_tokens'] == 0 or not result['raw'].strip():
                raise ValueError('invalid_token_counts')
            inspection = inspect_method(result['raw'])
            record['method_inspection'] = inspection
            # Require one canonical method field, not incidental mention of a name.
            record['name_pass'] = bool(inspection['name_pass'] and
                                      inspection['method_text'].strip() in METHODS)
            record['status'] = 'generated'
        except Exception as exc:
            record['status'] = 'generation_error'
            record['error'] = type(exc).__name__ + ': ' + str(exc)
            if isinstance(getattr(exc, 'raw', None), str):
                record['raw'] = exc.raw
            record['name_pass'] = False
        write_new(epoch_dir / ('answer_%02d.json' % index), record)
        answers.append(record)
        if task['validation_role'] == 'method_suitability':
            reviews.append(dict(id=task['id'], status='pending_review',
                generation_status=record['status'], prompt=task['prompt'], raw=record.get('raw'),
                evaluation=task.get('evaluation', {}), affects_stop=False,
                instructions='Assess rationale and work against visible needs; preferred example is not unique truth.'))
    write_new(epoch_dir / 'suitability_review_pending.json', reviews)
    name_answers = [a for a in answers if a['role'] == 'name_legality']
    hits = sum(a['name_pass'] for a in name_answers)
    healthy = all(a['status'] == 'generated' for a in answers)
    should_stop = healthy and hits == 3
    summary = dict(epoch=epoch, attempted=len(answers), generated=sum(a['status']=='generated' for a in answers),
        name_pass_count=hits, name_denominator=3, should_stop_for_name=should_stop,
        status=('name_target_met' if should_stop else 'continue' if healthy else 'diagnostic_failed'),
        semantic_suitability_evaluated=False, suitability_pending_count=3,
        suitability_affects_stop=False, final_test_started=False,
        diagnostic_requires_attention=not healthy,
        note='A successful name stop is not semantic suitability success. Diagnostic failure requires caller intervention.')
    write_new(epoch_dir / 'summary.json', summary)
    return summary
