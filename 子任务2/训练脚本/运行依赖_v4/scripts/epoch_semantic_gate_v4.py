"""External-review early-stop gate. Standard library only; never generates or trains."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
_spec = importlib.util.spec_from_file_location('_v4_epoch_helper', Path(__file__).with_name('epoch_validation_v4.py'))
_helper = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helper)
canonical = _helper.canonical
METHODS = _helper.METHODS


def decide_gate(answers, reviews, config, answers_sha256):
    """Recompute on source artifacts, never trust a previous gate summary.
    No grading of work/edges. Review applicable means selected method fits the task.
    Pending review pauses. Only complete bound reviews allow stop or next epoch.
    """
    result = dict(status='failed', action='pause', should_stop=False,
                  work_or_dependency_scores_used=False, rows=[])
    try:
        ids = config['question_ids']; threshold = config['required_passes']
        if not isinstance(ids, list) or not ids or not all(isinstance(i,str) and i for i in ids) or len(set(ids)) != len(ids):
            raise ValueError('invalid_question_ids')
        if type(threshold) is not int or threshold != len(ids):
            raise ValueError('explicit_all_N_threshold_required')
        if type(answers.get('epoch')) is not int or answers['epoch'] < 1 or not answers.get('run_fingerprint'):
            raise ValueError('missing_epoch_or_run_identity')
        result.update(epoch=answers['epoch'], run_fingerprint=answers['run_fingerprint'], required_passes=threshold,
                      answers_sha256=answers_sha256, config_sha256=canonical(config))
        rows=answers['answers']
        if len(rows)!=len(ids) or len({x['id'] for x in rows})!=len(ids) or {x['id'] for x in rows}!=set(ids):
            raise ValueError('answer_set_mismatch')
        for row in rows:
            if row.get('status')!='generated' or row.get('input_truncated') is not False or row.get('truncated') is not False:
                raise ValueError('generation_failure_or_truncation:'+row['id'])
            if not isinstance(row.get('raw'),str) or not row['raw'].strip() or not isinstance(row.get('messages'),list) or not row['messages']:
                raise ValueError('missing_raw_or_input:'+row['id'])
        if reviews is None:
            result.update(status='pending_review', missing_ids=ids)
            return result
        if (reviews.get('epoch') != answers['epoch'] or reviews.get('run_fingerprint') != answers['run_fingerprint']
            or reviews.get('answers_sha256') != answers_sha256):
            raise ValueError('review_run_or_answer_hash_mismatch')
        decisions=reviews.get('decisions',[])
        if not isinstance(decisions,list) or len({d['id'] for d in decisions})!=len(decisions):
            raise ValueError('duplicate_or_invalid_decisions')
        if any(d['id'] not in ids for d in decisions):raise ValueError('unknown_review_question')
        by_id={x['id']:x for x in rows}; judged={}
        for d in decisions:
            row=by_id[d['id']]
            if d.get('raw_sha256')!=hashlib.sha256(row['raw'].encode('utf-8')).hexdigest() or d.get('input_sha256')!=canonical(row['messages']):
                raise ValueError('review_item_hash_mismatch:'+d['id'])
            if type(d.get('applicable')) is not bool or not isinstance(d.get('reviewer'),str) or not d['reviewer'].strip() or not isinstance(d.get('rationale'),str) or not d['rationale'].strip():
                raise ValueError('incomplete_semantic_judgment:'+d['id'])
            check=_helper.inspect_method(row['raw'])
            legal=bool(check['name_pass'] and check['method_text'].strip() in METHODS)
            judged[d['id']]=dict(id=d['id'],method=check.get('method_text'),legal=legal,
                                 applicable=d['applicable'],passed=legal and d['applicable'],
                                 reviewer=d['reviewer'],rationale=d['rationale'])
        result['rows']=[judged[i] for i in ids if i in judged]
        missing=[i for i in ids if i not in judged]
        if missing:
            result.update(status='pending_review', missing_ids=missing)
            return result
        count=sum(x['passed'] for x in judged.values())
        passed=count==threshold
        result.update(status='passed' if passed else 'not_met', action='stop' if passed else 'continue',
                      should_stop=passed,pass_count=count, reviewed=len(judged))
    except (KeyError,ValueError,TypeError) as exc:
        result.update(status='failed',action='pause',should_stop=False,error=type(exc).__name__+': '+str(exc))
    return result


def evaluate_gate(answers_path, reviews_path, config_path, output_dir):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=False)
    raw_inputs={}; parsed={}
    try:
        for key,path in [('answers',answers_path),('reviews',reviews_path),('config',config_path)]:
            if key=='reviews' and (path is None or not Path(path).exists()):
                parsed[key]=None;continue
            raw=Path(path).read_bytes();raw_inputs[key]=raw
            with (out/(key+'.input.json')).open('xb') as f:f.write(raw)
            parsed[key]=json.loads(raw.decode('utf-8-sig'))
        summary=decide_gate(parsed['answers'],parsed['reviews'],parsed['config'],hashlib.sha256(raw_inputs['answers']).hexdigest())
    except Exception as exc:
        summary=dict(status='failed',action='pause',should_stop=False,error=type(exc).__name__+': '+str(exc))
    with (out/'gate_summary.json').open('x',encoding='utf-8') as f:json.dump(summary,f,ensure_ascii=False,indent=2)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--answers',required=True);parser.add_argument('--reviews')
    parser.add_argument('--config',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args()
    result=evaluate_gate(args.answers,args.reviews,args.config,args.out)
    print(json.dumps(result,ensure_ascii=False))
    raise SystemExit(0 if result['status'] in ('passed','not_met') else 2)
