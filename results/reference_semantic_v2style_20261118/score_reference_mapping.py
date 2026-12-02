import json,hashlib
from pathlib import Path

def f1(tp,fp,fn):
 return 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0

def compute(answer,refworks,refedges,matches):
 pw=answer['工作'];rw=refworks
 pids=[x['id'] for x in pw];rids=[x['id'] for x in rw]
 assert len(pids)==len(set(pids)) and len(rids)==len(set(rids)), 'duplicate work IDs need explicit adjudication'
 mp={x['pred_id']:x['ref_id'] for x in matches}
 assert len(mp)==len(matches) and len(set(mp.values()))==len(matches)
 assert set(mp)<=set(pids) and set(mp.values())<=set(rids)
 tp=len(matches);fp=len(pw)-tp;fn=len(rw)-tp
 target={(e['from'],e['to']) for e in refedges}
 assert all(a in rids and b in rids for a,b in target)
 seen=set();dtp=0;dFP=[]
 for i,e in enumerate(answer['依赖']):
  a,b=e.get('from'),e.get('to');pair=(mp.get(a),mp.get(b))
  if a in mp and b in mp and pair in target and pair not in seen:
   seen.add(pair);dtp+=1
  else:dFP.append(dict(index=i,pred_from=a,pred_to=b,mapped=list(pair),reason='unmapped_or_not_reference_or_duplicate'))
 dfp=len(answer['依赖'])-dtp;dfn=len(target-seen)
 return dict(work_tp=tp,work_fp=fp,work_fn=fn,work_f1=f1(tp,fp,fn),dependency_tp=dtp,dependency_fp=dfp,dependency_fn=dfn,dependency_f1=f1(dtp,dfp,dfn),dependency_false_positives=dFP,dependency_missing=[list(x) for x in sorted(target-seen)],empty_dependency_both=(not target and not answer['依赖']))

if __name__=='__main__':
 rw=[{'id':'R1'},{'id':'R2'}];re=[{'from':'R1','to':'R2'}];a={'工作':[{'id':'A'},{'id':'B'}],'依赖':[{'from':'A','to':'B'}]};m=[{'pred_id':'A','ref_id':'R1'},{'pred_id':'B','ref_id':'R2'}]
 assert compute(a,rw,re,m)['dependency_f1']==1
 assert compute(a,rw,re,m[:1])['dependency_f1']==0
 a['依赖']*=2;z=compute(a,rw,re,m);assert z['dependency_tp']==1 and z['dependency_fp']==1
 assert f1(0,0,0)==0
 print('unit tests passed')
