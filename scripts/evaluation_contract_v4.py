"""V4 offline evaluation contract. No inference or semantic scoring.

External review format per response:
{id, input_fingerprint, generation_fingerprint, response_sha256,
 reviewer, metrics: {method|work|dependency:
 {status: scored|pending|not_applicable, score: number|null,
  reason: str, evidence: [exact response substrings]}}}

A scored zero may have no evidence only for absent content; reviewer must explain.
not_applicable is allowed only for dependency (no comparable information flow).
The reviewer, not this module, judges method applicability, including alternatives.
Evidence matching validates provenance, NOT the quality of semantic judgment.
"""
import hashlib
import json
import math
import unicodedata
from collections import Counter
from pathlib import Path

METRICS = ('method', 'work', 'dependency')
QUESTION_TYPES = ('plain_natural_requirement', 'model_grounded_prose', 'formal_or_code')
# Only explicit model identity is excluded. Precision, templates and decoding
# controls remain in the contract and may not be silently excluded.
IDENTITY_KEYS = frozenset(('model', 'model_id', 'model_name', 'model_path',
                           'adapter', 'adapter_id', 'adapter_path', 'run_id'))

class ContractError(ValueError):
    pass

def _hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()

def response_hash(response):
    if not isinstance(response, str):
        raise ContractError('response must be a string')
    return hashlib.sha256(response.encode('utf-8')).hexdigest()

def normalized_prompt(prompt):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ContractError('prompt must be nonempty text')
    # Conservative exact/whitespace duplicate detection, not semantic dedup.
    return ' '.join(unicodedata.normalize('NFC', prompt).split())

def validate_questions(questions):
    ids, prompts = set(), {}
    if not isinstance(questions, list):
        raise ContractError('questions must be a list')
    for q in questions:
        if not isinstance(q, dict):
            raise ContractError('question must be an object')
        ident = q.get('id')
        if not isinstance(ident, str) or not ident or ident in ids:
            raise ContractError('missing or duplicate question id')
        ids.add(ident)
        key = normalized_prompt(q.get('prompt'))
        if key in prompts:
            raise ContractError('duplicate prompt: %s / %s' % (prompts[key], ident))
        prompts[key] = ident
        if q.get('question_type') not in QUESTION_TYPES:
            raise ContractError('missing/unknown question_type: ' + ident)
    return questions

def build_test_messages(system, questions):
    """Reject duplicates rather than silently choose a reference/label.
    Output intentionally excludes source, references and acceptable methods.
    """
    if not isinstance(system, str) or not system.strip():
        raise ContractError('system must be explicit nonempty text')
    validate_questions(questions)
    return {q['id']: [{'role': 'system', 'content': system},
                     {'role': 'user', 'content': q['prompt']}] for q in questions}

def input_fingerprint(messages):
    if (not isinstance(messages, list) or len(messages) != 2 or
        any(not isinstance(m, dict) for m in messages) or
        [m.get('role') for m in messages] != ['system', 'user'] or
        any(set(m) != {'role', 'content'} or not isinstance(m['content'], str)
            or not m['content'].strip() for m in messages)):
        raise ContractError('messages must be exactly system + user text')
    return _hash(messages)

def generation_fingerprint(params):
    if not isinstance(params, dict) or not params:
        raise ContractError('explicit generation parameters required')
    effective = {k: v for k, v in params.items() if k not in IDENTITY_KEYS}
    if not effective:
        raise ContractError('no effective generation parameters')
    try:
        return _hash(effective)
    except (TypeError, ValueError) as exc:
        raise ContractError('generation parameters must be finite JSON') from exc

def make_run_record(ident, messages, generation_params, response, model_identity):
    """Caller must include effective precision, template, tokenizer and decoding
    settings in generation_params, not only flags that differ from defaults.
    """
    if not isinstance(ident, str) or not ident:
        raise ContractError('run requires id')
    return {'id': ident, 'model_identity': model_identity,
        'messages': messages, 'generation_params': generation_params,
        'response': response, 'input_fingerprint': input_fingerprint(messages),
        'generation_fingerprint': generation_fingerprint(generation_params),
        'response_sha256': response_hash(response)}

def validate_run(run):
    if not isinstance(run, dict):
        raise ContractError('run must be an object')
    if not isinstance(run.get('id'), str) or not run['id']:
        raise ContractError('run requires id')
    for key, actual in (
        ('input_fingerprint', input_fingerprint(run.get('messages'))),
        ('generation_fingerprint', generation_fingerprint(run.get('generation_params'))),
        ('response_sha256', response_hash(run.get('response')))):
        if run.get(key) != actual:
            raise ContractError('stale/tampered run ' + key)
    return run

def _index(rows, what):
    if not isinstance(rows, list):
        raise ContractError(what + ' must be a list')
    result = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('id'), str) or not row['id']:
            raise ContractError(what + ' requires id')
        if row['id'] in result:
            raise ContractError('duplicate ' + what + ': ' + row['id'])
        result[row['id']] = row
    return result

def validate_paired_runs(base_runs, adapter_runs):
    """Full paired comparison requires same question IDs, input and settings.
    Model identity and responses are expected to differ.
    """
    base, adapter = _index(base_runs, 'base run'), _index(adapter_runs, 'adapter run')
    if base.keys() != adapter.keys():
        raise ContractError('paired runs have different question IDs')
    for ident in base:
        left, right = validate_run(base[ident]), validate_run(adapter[ident])
        if any(left[k] != right[k] for k in ('input_fingerprint', 'generation_fingerprint')):
            raise ContractError('unfair paired input/settings: ' + ident)
    return {'paired_count': len(base), 'question_ids': sorted(base)}

def load_semantic_reviews(source, runs):
    """Load externally authored judgments, binding each to input/config/response.
    Does not inspect accept_methods or derive scores from method names.
    Missing entire reviews are allowed, never replaced by zeros.
    """
    if isinstance(source, (str, Path)):
        source = json.loads(Path(source).read_text(encoding='utf-8'))
    indexed_runs = _index(runs, 'run')
    for run in indexed_runs.values():
        validate_run(run)
    reviews = _index(source, 'review')
    for ident, review in reviews.items():
        if ident not in indexed_runs:
            raise ContractError('review for unknown/unavailable run: ' + ident)
        run = indexed_runs[ident]
        for key in ('input_fingerprint', 'generation_fingerprint', 'response_sha256'):
            if review.get(key) != run[key]:
                raise ContractError('review provenance mismatch: ' + ident + '/' + key)
        if not isinstance(review.get('reviewer'), str) or not review['reviewer'].strip():
            raise ContractError('reviewer required')
        metrics = review.get('metrics')
        if not isinstance(metrics, dict) or set(metrics) != set(METRICS):
            raise ContractError('review must explicitly contain all three metrics')
        for name, metric in metrics.items():
            if not isinstance(metric, dict):
                raise ContractError('metric must be object')
            status, score = metric.get('status'), metric.get('score')
            if not isinstance(metric.get('reason'), str) or not metric['reason'].strip():
                raise ContractError('every metric needs a reason')
            if status == 'scored':
                if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
                    raise ContractError('scored metric must be finite 0..1')
            elif status in ('pending', 'not_applicable'):
                if score is not None or 'score' not in metric:
                    raise ContractError('unscored metric must explicitly use null')
                if status == 'not_applicable' and name != 'dependency':
                    raise ContractError('only dependency supports not_applicable')
            else:
                raise ContractError('unknown metric status')
            evidence = metric.get('evidence')
            if not isinstance(evidence, list) or any(not isinstance(e, str) or not e or e not in run['response'] for e in evidence):
                raise ContractError('evidence must be exact response substrings')
            if status == 'scored' and score > 0 and not evidence:
                raise ContractError('positive score requires response evidence')
    return reviews

def aggregate(questions, runs, review_source, system):
    """Means use only scored judgments; counts expose omissions and N/A.
    Also report complete-case means so partial averages are not mistaken for
    all-question scores. Must be called separately for each model.
    """
    expected = build_test_messages(system, questions)
    indexed_runs = _index(runs, 'run')
    if not indexed_runs.keys() <= expected.keys():
        raise ContractError('run not in test set')
    for ident, run in indexed_runs.items():
        validate_run(run)
        if run['input_fingerprint'] != input_fingerprint(expected[ident]):
            raise ContractError('run does not match supplied test input: ' + ident)
    reviews = load_semantic_reviews(review_source, runs)
    groups = {}
    for group in QUESTION_TYPES:
        group_questions = [q for q in questions if q['question_type'] == group]
        group_ids = [q['id'] for q in group_questions]
        complete = [i for i in group_ids if i in reviews and all(
            reviews[i]['metrics'][m]['status'] == 'scored' for m in METRICS)]
        item = {'n_questions': len(group_ids),
                'n_runs': sum(i in indexed_runs for i in group_ids),
                'n_missing_runs': sum(i not in indexed_runs for i in group_ids),
                'n_reviews': sum(i in reviews for i in group_ids),
                'n_missing_reviews': sum(i not in reviews for i in group_ids),
                'complete_case_n': len(complete), 'metrics': {}}
        for name in METRICS:
            vals = [reviews[i]['metrics'][name]['score'] for i in group_ids
                    if i in reviews and reviews[i]['metrics'][name]['status'] == 'scored']
            counts = Counter(reviews[i]['metrics'][name]['status'] for i in group_ids if i in reviews)
            item['metrics'][name] = {'mean': sum(vals)/len(vals) if vals else None,
                'n_scored': len(vals), 'n_pending': counts['pending'],
                'n_not_applicable': counts['not_applicable'],
                'n_missing_review': item['n_missing_reviews'],
                'coverage': len(vals)/len(group_ids) if group_ids else None,
                'complete_case_mean': sum(reviews[i]['metrics'][name]['score'] for i in complete)/len(complete) if complete else None}
        groups[group] = item
    return {'scope': 'external semantic judgments; per-metric partial means, not automatic gold scoring',
            'n_questions': len(questions), 'groups': groups}
