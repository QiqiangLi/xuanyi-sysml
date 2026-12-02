#!/usr/bin/env python3
"""v2 兼容重建版评分入口。支持旧 accept_methods/references schema。v3 请使用评分脚本_v3.py。"""
from __future__ import annotations
import argparse, hashlib, json, re
from pathlib import Path
METHODS = {"OOSEM", "RFLP", "SYSMOD", "Harmony-SE", "Arcadia", "MagicGrid"}
ALIASES = {x.lower(): x for x in METHODS}
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
def tokens(value) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", str(value).lower()))
def lexical(a, b) -> float:
    x, y = tokens(a), tokens(b)
    return len(x & y) / max(1, len(x | y))
def f1(tp, fp, fn):
    return 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)
def normalize_method(value):
    raw = str(value or "").strip()
    return raw if raw in METHODS else ALIASES.get(raw.lower())
def work_text(x):
    return " ".join(str(x.get(k, "")) for k in ("内容", "读取", "产出"))
def validate_answer(answer):
    issues = []
    if not isinstance(answer, dict) or not isinstance(answer.get("方法"), str): return ["missing_method"]
    works = answer.get("工作")
    if not isinstance(works, list) or not works: return ["empty_works"]
    ids = [x.get("id") for x in works if isinstance(x, dict)]
    if ids != [f"W{i}" for i in range(1, len(ids) + 1)]: issues.append("invalid_work_ids")
    edges = answer.get("依赖", [])
    if not isinstance(edges, list): return issues + ["dependencies_not_array"]
    pairs = [(x.get("from"), x.get("to")) for x in edges if isinstance(x, dict)]
    if len(pairs) != len(set(pairs)): issues.append("duplicate_edge")
    if any(a not in ids or b not in ids or a == b for a, b in pairs): issues.append("invalid_endpoint")
    return issues
def match_works(pred, gold):
    pairs = sorted(((lexical(work_text(a), work_text(b)), i, j) for i, a in enumerate(pred) for j, b in enumerate(gold)), reverse=True)
    used_p, used_g = set(), set()
    for score, i, j in pairs:
        if score < 0.25 or i in used_p or j in used_g: continue
        used_p.add(i); used_g.add(j)
    return f1(len(used_p), len(pred) - len(used_p), len(gold) - len(used_p))
def score_plan(pred, gold):
    issues = validate_answer(pred)
    pw = pred.get("工作", []) if isinstance(pred, dict) else []
    gw = gold.get("atomic_works", gold.get("工作", [])) if isinstance(gold, dict) else []
    work_f1 = match_works(pw, gw)
    actual = {(x.get("from"), x.get("to")) for x in pred.get("依赖", []) if isinstance(x, dict)}
    target = {(x.get("from"), x.get("to")) for x in gold.get("dependencies", gold.get("依赖", [])) if isinstance(x, dict)}
    tp = len(actual & target)
    dep = f1(tp, len(actual - target), len(target - actual))
    return {"work_f1": work_f1, "dependency_f1": dep, "dependency_issues": issues}
def score_row(task, record):
    refs = task.get("references", {})
    if not isinstance(record, dict) or not isinstance(refs, dict):
        return {"parsed": False, "unscorable_reason": "parse_failed"}
    method = normalize_method(record.get("方法"))
    accepted = {normalize_method(x) for x in task.get("accept_methods", [])}
    method_hit = float(method in accepted)
    candidates = []
    for name, ref in refs.items():
        metrics = score_plan(record, ref)
        candidates.append((float(method == normalize_method(name)), metrics["work_f1"], metrics["dependency_f1"], name, metrics))
    if not candidates: return {"parsed": True, "method_hit": method_hit, "unscorable_reason": "no_reference"}
    best = max(candidates, key=lambda x: (x[0], x[1], x[2]))
    return {"parsed": True, "method": method, "method_hit": method_hit, "reference_method": best[3], **best[4]}
def self_test():
    task = {"accept_methods": ["OOSEM"], "references": {"OOSEM": {"atomic_works": [{"id": "W1", "内容": "整理需求", "读取": [], "产出": "需求表"}], "dependencies": []}}}
    row = score_row(task, {"方法": "OOSEM", "工作": [{"id": "W1", "内容": "整理需求", "读取": [], "产出": "需求表"}], "依赖": []})
    assert row["parsed"] and row["method_hit"] == 1 and row["work_f1"] == 1
    print("SELFTEST OK")
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.self_test: self_test(); return
    if not all((args.tasks, args.answers, args.out)): parser.error("--tasks、--answers、--out 必须同时提供")
    tasks = json.loads(args.tasks.read_text(encoding="utf-8-sig"))
    answers = json.loads(args.answers.read_text(encoding="utf-8-sig"))
    by_id = {x["id"]: x for x in answers}
    rows = [dict({"id": t["id"]}, **score_row(t, by_id.get(t["id"], {}).get("parsed"))) for t in tasks]
    summary = {"count": len(rows), "parsed_rate": sum(x.get("parsed", False) for x in rows) / max(1, len(rows)), "method_hit_rate": sum(x.get("method_hit", 0) for x in rows) / max(1, len(rows)), "work_f1": sum(x.get("work_f1", 0) for x in rows) / max(1, len(rows)), "dependency_f1": sum(x.get("dependency_f1", 0) for x in rows) / max(1, len(rows)), "semantic_match_enabled": False, "tasks_sha256": sha256(args.tasks), "answers_sha256": sha256(args.answers), "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False))
if __name__ == "__main__":
    main()


