import json,re,hashlib
from pathlib import Path
from fractions import Fraction
import argparse
parser = argparse.ArgumentParser(description='汇总已完成的 v5.1 语义标注')
parser.add_argument('--review-dir', type=Path, required=True)
parser.add_argument('--reference', type=Path, required=True)
args = parser.parse_args()
p = args.review_dir
read=lambda x:json.loads((p/x).read_text(encoding='utf8'))
q=read('semantic_review_queue.json'); a=read('semantic_annotations.json'); key=read('review_key.json'); rows=read('assessed_rows.json'); refs=json.loads(args.reference.read_text(encoding='utf-8-sig')); ref={r['id']:r for r in refs}
assert len(ref)==200 and len(rows)==400 and len(q)==320 and set(a)=={v['review_id'] for v in q}
review={}
for item in q:
 rid=item['review_id']; ann=a[rid]; assert len(ann['map'])==len(item['pred'])
 hits=set(); extras=set()
 for label in ann['map']:
  for atom in label.split('+'):
   if re.fullmatch(r'g[1-9][0-9]*',atom):
    i=int(atom[1:]); assert i<=len(item['gold']); hits.add(i)
   else:
    assert re.fullmatch(r'x[1-9][0-9]*',atom),(rid,atom); extras.add(atom)
 tp=len(hits); fn=len(item['gold'])-tp; fp=len(extras); score=Fraction(tp,tp+fn+fp)
 alternatives=[]
 if len(item['solutions'])>1:
  assert rid in ('R093','R148') and len(item['solutions'])==2
  alternatives.append({'reference':item['solutions'][1], 'TP':0,'FN':1,'FP':len(item['pred']),'score_fraction':'0','note':'未明确请求复用现有达标结果的引用及接入方式，按该替代方案判无命中；可能存在语义边界。'})
 where=key[rid]; review[(where['phase'],where['id'])]={'review_id':rid,'reference':item['gold'],'mapping':ann['map'],'TP':tp,'FN':fn,'FP':fp,'score_fraction':str(score),'other_solutions':alternatives,'uncertain':ann['uncertain'] or bool(alternatives),'note':ann['note']}
out=[]
for r in rows:
 t=ref[r['id']]; assessment=r['assessment']; pos=t['need_retrieval']; info=review.get((r['phase'],r['id']))
 if info: score=Fraction(info['score_fraction'])
 else:
  assert not assessment['semantic_review_needed']
  if pos: score=Fraction(0); note='正例输出无效或判定无需检索。'
  else: score=Fraction(int(assessment['valid_output'] and not assessment['parsed']['need_retrieval'] and not assessment['parsed']['retrieval_targets'])); note='负例有效 false 且空目标得 1，否则为 0。'
  info={'note':note,'uncertain':False}
 out.append({'id':r['id'],'phase':r['phase'],'score':float(score),'score_fraction':str(score),'assessment':info})
summary={}
for phase in ('baseline','finetuned'):
 part=[r for r in out if r['phase']==phase]; assert len(part)==200 and len({r['id'] for r in part})==200
 avg=sum((Fraction(r['score_fraction']) for r in part),Fraction())/200
 summary[phase]={'count':len(part),'mean':float(avg),'mean_fraction':str(avg),'uncertain_count':sum(r['assessment']['uncertain'] for r in part)}
result={'status':'semantic_ai_initial_not_user_acceptance','scoring':'正例 TP/(TP+FN+FP)，负例有效 false 且空目标 1 否则 0，200题平均；完整替代方案分别计算取最高。','reference_sha256':hashlib.sha256(args.reference.read_bytes()).hexdigest(),'comparison':summary,'items':out}
(p/'semantic_initial_scores.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(summary,ensure_ascii=False))
