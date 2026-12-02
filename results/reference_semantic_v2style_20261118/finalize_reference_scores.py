import json,hashlib,statistics,importlib.util
from pathlib import Path
P=Path(__file__).parent
H=lambda b:hashlib.sha256(b).hexdigest()
def require(v,msg):
 if not v:raise ValueError(msg)
inputs={}
def read(f):
 b=f.read_bytes();inputs[str(f.relative_to(P.parent.parent))]=H(b);return json.loads(b)
sp=importlib.util.spec_from_file_location('score',P/'score_reference_mapping.py');mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod)
inputs['score_reference_mapping.py']=H((P/'score_reference_mapping.py').read_bytes())
inputs['finalize_reference_scores.py']=H(Path(__file__).read_bytes())
meta={x['answer_id']:x for x in read(P.parent/'final_verified_metrics.json')['rows']}
tests={x['id']:x for x in read(P.parent.parent/'data/test_v3.json')}
# Adjudicated against original quoted contributions before aggregate scores.
changes={'2906d04fc05ed8d6':('remove','W4','W2','Designing state transitions does not obtain/confirm unknown state facts or distinguish unsettled rules.'),'8aefe84a0d5d253e':('remove','W5','W4','Generic unified-contract acceptance lacks the reference-critical field semantics and direction consistency evidence.'),'c1b7e2be8ab2cbea':('add','W3','W2','Specific normal/exception use cases and interaction nodes use already defined service boundaries; equivalent core scenario-boundary function.')}
dispute='c0b16006dcefca8d'
rows=[];decisions=[];recovery=None
for i in range(1,4):
 packet=read(P/f'packet_{i}.json');mapping=read(P/f'mapping_{i}.json');cross=read(P/f'cross_review_{i}.json')
 mm={x['answer_id']:x for x in mapping['items']};cc={x['answer_id']:x for x in cross['items']}
 require(len(mm)==len(cc)==28,'batch coverage')
 for x in packet['items']:
  aid=x['answer_id'];m=mm[aid];c=cc[aid];md=meta[aid];q=tests[x['question_id']]
  require(H(x['response'].encode())==x['response_sha256']==m['response_sha256']==c['response_sha256']==md['response_sha256'],'response binding')
  require(md['id']==x['question_id'] and q['prompt']==x['prompt'],'question binding')
  refs=[(k,v) for k,v in q['references'].items() if v['atomic_works']==x['reference_works'] and v['dependencies']==x['reference_dependencies']]
  require(bool(refs),'reference not frozen dataset')
  pairs=[dict(v) for v in m['matches']]
  if aid in changes:
   action,a,b,reason=changes[aid];old=[v for v in pairs if (v['pred_id'],v['ref_id'])==(a,b)]
   if action=='remove':require(len(old)==1,'missing removal');pairs.remove(old[0])
   else:require(not old,'existing addition');pairs.append({'pred_id':a,'ref_id':b})
   decisions.append(dict(answer_id=aid,action=action,pred_id=a,ref_id=b,reason=reason,cross_review=c))
  if aid==dispute:decisions.append(dict(answer_id=aid,action='retain_despite_suggested_removal',pred_id='W4',ref_id='W4',reason='The contribution explicitly plans post-selection configuration consistency review, reads role traceability, gap record and release rules, and outputs a gap-closure plan. This fulfills the core re-verification/closure function; omitted version recording is treated as secondary, not absence of the whole work. Removal is separately quantified as sensitivity.',cross_review=c))
  native=True
  try:a=json.loads(x['response'])
  except json.JSONDecodeError:
   native=False;r=c['recovery_only'];pos=r['edit']['char_offset_zero_based'];fixed=x['response'][:pos]+']'+x['response'][pos:]
   require(fixed==r['recovered_response'] and H(fixed.encode())==r['recovered_response_sha256'],'recovery edit mismatch')
   a=json.loads(fixed);pairs=r['matches'];recovery=r
  method=a['方法'];legal=method in ['OOSEM','SYSMOD','PBSE','RePoSyD','Arcadia','OPM','JPL State Analysis'];hit=method in q['accept_methods']
  require(legal==md['name_legal'],'name legality disagreement')
  score=mod.compute(a,x['reference_works'],x['reference_dependencies'],pairs)
  # Independent set-intersection count check, with duplicate predicted edges retained in FP denominator.
  mp={v['pred_id']:v['ref_id'] for v in pairs};g={(v['from'],v['to']) for v in x['reference_dependencies']};pe=[(mp.get(v.get('from')),mp.get(v.get('to'))) for v in a['依赖']];dt=len(g.intersection(pe))
  require((dt,len(pe)-dt,len(g)-dt)==(score['dependency_tp'],score['dependency_fp'],score['dependency_fn']),'independent D counts')
  row=dict(answer_id=aid,question_id=x['question_id'],kind=md['kind'],group=md['group'],response_sha256=x['response_sha256'],native_parse_success=native,content_recovery_only=not native,method=method,name_legal=legal,accept_methods=q['accept_methods'],reference_method_hit=hit,reference_keys_with_identical_content=[k for k,v in refs],final_matches=pairs,**score)
  if aid==dispute:row['remove_disputed_match_sensitivity']=mod.compute(a,x['reference_works'],x['reference_dependencies'],[v for v in pairs if (v['pred_id'],v['ref_id'])!=('W4','W4')])
  rows.append(row)
require(len(rows)==len({x['answer_id'] for x in rows})==84,'84 coverage')
def summarize(v,branch):
 original=v;nfailed=sum(not x['native_parse_success'] for x in v)
 if branch=='native_available':v=[x for x in v if x['native_parse_success']]
 out={'n_total':len(original),'n_scored':len(v),'native_format_failed':nfailed,'method_hit_count':sum(x['reference_method_hit'] for x in original),'method_denominator':len(original),'legal_name_count':sum(x['name_legal'] for x in original)}
 for gate in ['independent','legal_name_gate','reference_method_hit_gate']:
  for metric in ['work_f1','dependency_f1']:
   vals=[(0 if branch=='native_failure_zero_sensitivity' and not x['native_parse_success'] else x[metric])*(1 if gate=='independent' else x['name_legal'] if gate=='legal_name_gate' else x['reference_method_hit']) for x in v]
   out[gate+'_'+metric]=statistics.mean(vals) if vals else None
 return out
summary={branch:{kind:{group:summarize([x for x in rows if x['kind']==kind and (group=='all' or x['group']==group)],branch) for group in ['all','plain_natural_requirement','model_grounded_prose','formal_or_code']} for kind in ['base','adapter']} for branch in ['native_available','content_recovery','native_failure_zero_sensitivity']}
require(sum(x['reference_method_hit'] for x in rows if x['kind']=='base')==0,'base method count');require(sum(x['reference_method_hit'] for x in rows if x['kind']=='adapter')==23,'adapter method count')
out=dict(protocol='reference semantic one-to-one mapping, remapped directed endpoint F1; macro question means; no method gate in independent scores',limitations=['Not identical to recovered V2 lexical scoring.','One fixed reference work/dependency graph per packet; no maximum-score reference shopping.','Different artifacts sharing an endpoint pair count as duplicate predicted edges, subsequent copies FP.','Empty denominator F1=0.','native_available has unequal available denominators 41/42; content recovery is explicitly non-native; zero-filled42 is sensitivity only.','Method hit means frozen accept_methods membership, not separate broad semantic applicability.'],input_sha256=inputs,adjudications=decisions,recovery_only=recovery,summary=summary,rows=rows)
for f in ['final_reference_scores.json','final_reference_scores.md']:require(not (P/f).exists(),'refuse overwrite '+f)
(P/'final_reference_scores.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
lines=['# Reference semantic mapping scores','',*['- '+s for s in out['limitations']],'','|Branch|Model|n scored/total|Work F1|Dependency F1|Legal gate W/D|Accept gate W/D|','|---|---|---|---|---|---|---|']
for b,models in summary.items():
 for k,groups in models.items():
  z=groups['all'];lines.append(f"|{b}|{k}|{z['n_scored']}/{z['n_total']}|{z['independent_work_f1']:.8f}|{z['independent_dependency_f1']:.8f}|{z['legal_name_gate_work_f1']:.8f}/{z['legal_name_gate_dependency_f1']:.8f}|{z['reference_method_hit_gate_work_f1']:.8f}/{z['reference_method_hit_gate_dependency_f1']:.8f}|")
lines+=['','Method accept hit: base 0/42; adapter 23/42.','Adjudication: remove two, add one; disputed PBSE match retained with separately stored deletion sensitivity.','Full group denominators, original quotes in cross reviews, final mappings, recovery edit, source hashes and per-answer counts in JSON.']
(P/'final_reference_scores.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print(json.dumps({b:{k:v['all'] for k,v in models.items()} for b,models in summary.items()},ensure_ascii=False,indent=2))
