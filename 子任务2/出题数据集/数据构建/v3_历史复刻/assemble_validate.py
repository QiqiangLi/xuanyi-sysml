import json,hashlib,re,difflib,collections
from pathlib import Path
P=Path(__file__).resolve().parent; A=P/'additions'; F=P/'frozen_v2'; O=P/'data'; O.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text('utf-8-sig'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n','utf-8')
def norm(x):return re.sub(r'\s+','',x)
def prompt(r):return r['prompt'] if 'prompt' in r else r['messages'][1]['content']
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
methods={'OOSEM','SYSMOD','Arcadia','OPM','PBSE','JPL State Analysis','RePoSyD'}
tr0=read(F/'训练集_v2.json');te0=read(F/'测试集_v2.json');sys=tr0[0]['messages'][0]['content']
removedtr=[r for r in tr0 if json.loads(r['messages'][2]['content'])['方法']=='RFLP'];removedte=[r for r in te0 if 'RFLP' in r['accept_methods']]
tr=[r for r in tr0 if r not in removedtr];te=[r for r in te0 if r not in removedte]
oldtr=list(tr);oldte=list(te);required=['arcadia_opm','jpl_reposyd','pbse']
missing=[str(A/(x+'_'+sp+'.json')) for x in required for sp in ['train','test'] if not (A/(x+'_'+sp+'.json')).exists()]
if missing: print(json.dumps({'status':'awaiting_additions','missing':missing}));raise SystemExit(0)
newtr=sum([read(A/(x+'_train.json')) for x in required],[]);newte=sum([read(A/(x+'_test.json')) for x in required],[])
errors=[];reviews=[]
def check_answer(id,a):
    if set(a)!={'方法','工作','依赖'}:errors.append((id,'answer_root'))
    if a['方法'] not in methods:errors.append((id,'method'))
    w=a['工作'];edges=a['依赖']; ids=[v['id'] for v in w]
    if ids!=['W'+str(i+1) for i in range(len(w))]:errors.append((id,'ids'))
    if len(set(norm(v['内容']) for v in w))!=len(w):errors.append((id,'duplicate_work'))
    outputs={v['产出']:v['id'] for v in w}
    if len(outputs)!=len(w):errors.append((id,'ambiguous_outputs'))
    expected=set()
    for v in w:
        if set(v)!={'id','内容','读取','产出'} or not isinstance(v['读取'],list):errors.append((id,'work_schema'))
        for item in v['读取']:
            if item in outputs:expected.add((outputs[item],v['id'],item))
    actual={(e['from'],e['to'],e['产出']) for e in edges}
    if expected!=actual:errors.append((id,'read_edge_mismatch',list(expected-actual),list(actual-expected)))
    if len(actual)!=len(edges):errors.append((id,'duplicate_edges'))
    for f,t,o in actual:
        if f not in ids or t not in ids or f==t:errors.append((id,'invalid_edge'))
    graph={i:[] for i in ids}
    for f,t,_ in actual:
        if f in graph:graph[f].append(t)
    def dfs(x,path):
        if x in path:return True
        return any(dfs(y,path|{x}) for y in graph.get(x,[]))
    if any(dfs(i,set()) for i in ids):errors.append((id,'cycle'))
    reviews.append({'id':id,'method':a['方法'],'works':len(w),'edges':len(edges),'structural_check':'pass' if not any(e[0]==id for e in errors) else 'fail'})
for r in newtr:
    if [x['role'] for x in r['messages']]!=['system','user','assistant']:errors.append((r['id'],'roles'))
    if r['messages'][0]['content']!=sys:errors.append((r['id'],'system_changed'))
    check_answer(r['id'],json.loads(r['messages'][2]['content']))
for r in newte:
    if not set(r['accept_methods'])<=methods:errors.append((r['id'],'accept_methods'))
    for m,a in r['references'].items():check_answer(r['id'],{'方法':m,'工作':a['atomic_works'],'依赖':a['dependencies']})
tr+=newtr;te+=newte
allrows=tr+te
if len({r['id'] for r in allrows})!=len(allrows):errors.append(('global','duplicate_ids'))
exact=[(a['id'],b['id']) for a in tr for b in te if norm(prompt(a))==norm(prompt(b))]
if exact:errors.append(('global','train_test_exact',exact))
near=[]
for a in newtr:
    for b in te:
        sim=difflib.SequenceMatcher(None,norm(prompt(a)),norm(prompt(b))).ratio()
        if sim>=.62:near.append({'train':a['id'],'test':b['id'],'similarity':round(sim,4)})
leak=[]
for r in newtr+newte:
    found=[m for m in methods if m.lower() in prompt(r).lower()]
    if found:leak.append({'id':r['id'],'names':found})
# Original rows retained semantically byte-for-byte within serialized objects, source frozen files retain original bytes.
assert tr[:len(oldtr)]==oldtr and te[:len(oldte)]==oldte
mapping={'latest_user_change':'Remove all RFLP training rows and whole tests accepting RFLP, then expand seven-method coverage; keep original V2 untouched.','removed_train':[{'id':r['id'],'sha256_canonical':digest(r)} for r in removedtr],'removed_test':[{'id':r['id'],'sha256_canonical':digest(r)} for r in removedte],'retained_train':[{'id':r['id'],'sha256_canonical':digest(r)} for r in oldtr],'retained_test':[{'id':r['id'],'sha256_canonical':digest(r)} for r in oldte]}
report={'status':'structural_pass_pending_semantic_review' if not errors else 'fail','train_count':len(tr),'test_count':len(te),'retained_train_count':len(oldtr),'retained_test_count':len(oldte),'added_train':len(newtr),'added_test':len(newte),'train_methods':dict(collections.Counter(json.loads(r['messages'][2]['content'])['方法'] for r in tr)),'test_methods_memberships':dict(collections.Counter(m for r in te for m in r['accept_methods'])),'errors':errors,'train_test_exact_duplicates':exact,'new_train_test_similarity_flags':near,'visible_method_name_flags':leak,'new_answer_structure':reviews,'original_rows_changed':False,'note':'New additions individually authored; inherited V2 quality defects are not silently repaired. Same-source feasibility data, not independent generalization benchmark. No training launched.'}
dump(P/'audit'/'rfpl_removal_mapping.json',mapping);dump(P/'audit'/'data_validation.json',report)
if not errors:
    dump(O/'train_v3.json',tr);dump(O/'test_v3.json',te)
    dump(O/'data_manifest.json',{'status':report['status'],'train_sha256':hashlib.sha256((O/'train_v3.json').read_bytes()).hexdigest(),'test_sha256':hashlib.sha256((O/'test_v3.json').read_bytes()).hexdigest(),'system_sha256':hashlib.sha256(sys.encode()).hexdigest(),'primary_metric_policy':'If the generated method name is not a valid canonical allowed name, all three per-question primary scores are zero; same frozen policy for base and adapter. Ungated work/dependency diagnostics remain separate.','scripts_status':'Historical training/generation originals not recovered; compatibility reconstruction must not be claimed exact.'})
print(json.dumps({k:v for k,v in report.items() if k!='new_answer_structure'},ensure_ascii=False,indent=2))
