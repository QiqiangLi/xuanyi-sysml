"""Candidate only. Call AFTER PEFT preparation and BEFORE LoRA injection.
Does not modify frozen training code. Does not load a model on import.
Never casts quantized Parameter subclasses or whole modules.
"""
def restore_frozen_vocab_bf16(model, torch_module=None):
    if torch_module is None:
        import torch as torch_module
    torch=torch_module
    if not getattr(model,'is_loaded_in_8bit',False):
        raise ValueError('expected 8bit base model')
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
