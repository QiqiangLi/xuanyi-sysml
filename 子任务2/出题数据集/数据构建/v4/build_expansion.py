from pathlib import Path
import json,copy,hashlib,collections,re,datetime
P=Path(__file__).parent
A=P/'additions_batch1'
rows=json.loads((A/'candidate_a.json').read_text('utf-8'))+json.loads((A/'candidate_b.json').read_text('utf-8'))
assert len(rows)==34 and sum(r['split']=='train' for r in rows)==20
train=json.loads((P/'data/train_balanced.json').read_text('utf-8'));test=json.loads((P/'data/test_v3.json').read_text('utf-8'))
assert len(train)==72 and len(test)==28
rev=P/'revisions/expansion_batch1';rev.mkdir(exist_ok=False)
for f in ['train_balanced.json','test_v3.json']:(rev/(f+'.before')).write_bytes((P/'data'/f).read_bytes())
system=train[0]['messages'][0]['content']
for r in train+test:
 plain=r['id'].startswith('HYB-OLD')
 r['question_type']='plain_natural_requirement' if plain else 'model_grounded_prose'
 r['grouping_basis']='ordinary task goal, no model-file or named-element input dependency' if plain else 'prose includes supplied named model elements, interfaces, types or model facts; not raw code'
 r['grouping_scope']='metadata_only_not_model_input'
for r in rows:
 assert r['answer']['方法']==r['method']
 common={'id':r['id'],'source':r['source'],'question_type':'plain_natural_requirement','grouping_basis':'authored ordinary-language requirement with all task-specific premises in prompt; no model identifiers or hidden file dependency','grouping_scope':'metadata_only_not_model_input','method_rationale':r['method_rationale'],'acceptable_alternatives':r['acceptable_alternatives'],'method_policy':'preferred exemplar is not exclusive; alternatives require substantive suitability assessment, not name-only acceptance'}
 if r['split']=='train':
  train.append({**common,'messages':[{'role':'system','content':system},{'role':'user','content':r['prompt']},{'role':'assistant','content':json.dumps(r['answer'],ensure_ascii=False,separators=(',',':'))}]})
 else:
  methods=[r['method']]+[a['method'] for a in r['acceptable_alternatives']]
  refs={}
  for m in dict.fromkeys(methods):
   rationale=r['method_rationale'] if m==r['method'] else next(a['condition'] for a in r['acceptable_alternatives'] if a['method']==m)
   refs[m]={'reasoning':rationale,'atomic_works':copy.deepcopy(r['answer']['工作']),'dependencies':copy.deepcopy(r['answer']['依赖']),'reference_scope':'task-coverage example; not unique decomposition or proof of method suitability'}
  test.append({**common,'prompt':r['prompt'],'accept_methods':list(dict.fromkeys(methods)),'references':refs,'preferred_example_method':r['method'],'method_acceptance':'conditions in acceptable_alternatives must be reviewed; flat list alone is insufficient; other suitable methods can be reviewed'})
# Validate full inputs and all explicit reading dependencies.
allids=[r['id'] for r in train+test];assert len(set(allids))==len(allids)
qtrain=[next(m['content'] for m in r['messages'] if m['role']=='user') for r in train];qtest=[r['prompt'] for r in test]
norm=lambda s:re.sub(r'\s+','',s)
assert len(set(map(norm,qtrain)))==len(qtrain);assert len(set(map(norm,qtest)))==len(qtest);assert not set(map(norm,qtrain))&set(map(norm,qtest))
validation=json.loads((P/'validation/validation_v4.json').read_text('utf-8'))
assert len(validation['items'])==6
assert not set(norm(r['prompt']) for r in validation['items'])&set(map(norm,qtrain+qtest))
for row in train+test:
 answers=[json.loads(next(m['content'] for m in row['messages'] if m['role']=='assistant'))] if 'messages' in row else [{'工作':v['atomic_works'],'依赖':v['dependencies']} for v in row['references'].values()]
 for a in answers:
  ws=a['工作'];ids=[w['id'] for w in ws];assert ids==['W'+str(i+1) for i in range(len(ws))]
  assert len({w['产出'] for w in ws})==len(ws)
  required={(u['id'],v['id'],u['产出']) for u in ws for v in ws if u['产出'] in v['读取']};actual={(e['from'],e['to'],e['产出']) for e in a['依赖']}
  assert required==actual,(row['id'],required-actual,actual-required);assert len(actual)==len(a['依赖'])
  edges={i:[] for i in ids}
  for u,v,_ in actual:assert u in edges and v in edges and u!=v;edges[u].append(v)
  def walk(i,path):
   assert i not in path,(row['id'],'cycle')
   for j in edges[i]:walk(j,path|{i})
  for i in ids:walk(i,set())
for file,data in [('train_balanced.json',train),('test_v3.json',test)]:
 content=json.dumps(data,ensure_ascii=False,indent=2)+'\n';(P/'data'/file).write_text(content,'utf-8');(rev/file).write_text(content,'utf-8')
summary={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'train_count':len(train),'test_count':len(test),'validation_count':6,'new_train':20,'new_test':14,'removed_test_ids':['HYB-OLD-T2-NEW-016'],'training_started':False,'train_target_counts':dict(collections.Counter(json.loads(r['messages'][2]['content'])['方法'] for r in train)),'test_acceptance_membership_counts':dict(collections.Counter(m for r in test for m in r['accept_methods'])),'test_counts_note':'acceptance memberships overlap; not mutually exclusive class counts','groups':{'train':dict(collections.Counter(r['question_type'] for r in train)),'test':dict(collections.Counter(r['question_type'] for r in test))},'formal_or_code_count':0,'checks':'unique IDs; no exact/whitespace duplicate prompts within or across splits; validation distinct; all direct read edges exact and acyclic; these are not semantic guarantees','files':{f:hashlib.sha256((P/'data'/f).read_bytes()).hexdigest() for f in ['train_balanced.json','test_v3.json']},'candidate_sha256':{f:hashlib.sha256((A/f).read_bytes()).hexdigest() for f in ['candidate_a.json','candidate_b.json']}}
(P/'dataset_manifest_current.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),'utf-8');(rev/'manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),'utf-8');print(json.dumps(summary,ensure_ascii=False))
