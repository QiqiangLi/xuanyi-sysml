#!/usr/bin/env python3
"""子任务2自主生成答案的确定性评分器。"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path

METHODS = {"OOSEM", "RFLP", "SYSMOD", "Harmony-SE", "Arcadia", "MagicGrid"}
METHOD_ALIASES = {
    "oosem": "OOSEM", "object oriented systems engineering": "OOSEM", "面向对象系统工程": "OOSEM",
    "rflp": "RFLP", "requirements function logical physical": "RFLP", "需求功能逻辑物理": "RFLP",
    "sysmod": "SYSMOD", "sysmod方法": "SYSMOD", "harmony-se": "Harmony-SE",
    "arcadia": "Arcadia", "magicgrid": "MagicGrid",
}

def words(text: str) -> set[str]:
    pieces = re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]", str(text).lower())
    return {piece for piece in pieces if piece.isascii() or "\u4e00" <= piece <= "\u9fff"}

def work_text(item: dict) -> str:
    return " ".join(str(item.get(key, "")) for key in ("内容", "读取", "产出"))

def f1(tp: int, fp: int, fn: int) -> float:
    return 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)

def normalize_method(value: object) -> str | None:
    """只归一化明确的方法名或别名，不从任务描述推断方法。"""
    raw = str(value or "").strip()
    if raw in METHODS:
        return raw
    lowered = raw.lower()
    if lowered in METHOD_ALIASES:
        return METHOD_ALIASES[lowered]
    for method in METHODS:
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(method.lower())}(?![A-Za-z0-9])", lowered):
            return method
    return None

def match_works(predicted: list, reference: list) -> tuple[int, int, int]:
    unmatched = set(range(len(reference))); tp = 0
    for item in predicted:
        if not isinstance(item, dict): continue
        candidate = words(work_text(item)); best = None; best_score = 0.0
        for index in unmatched:
            target = words(work_text(reference[index]))
            score = len(candidate & target) / max(1, len(candidate | target))
            if score > best_score: best_score, best = score, index
        if best is not None and best_score >= 0.25:
            unmatched.remove(best); tp += 1
    return tp, len(predicted) - tp, len(reference) - tp

def dependency_issues(answer: dict, reference: dict) -> list[str]:
    works = answer.get("工作", []); ids = {x.get("id") for x in works if isinstance(x, dict)}
    edges = [x for x in answer.get("依赖", []) if isinstance(x, dict)]
    pairs = [(x.get("from"), x.get("to")) for x in edges]; issues = []
    if any(a not in ids or b not in ids for a, b in pairs): issues.append("invalid_endpoint")
    if len(set(pairs)) != len(pairs): issues.append("duplicate_edge")
    target = {(x.get("from"), x.get("to")) for x in reference.get("dependencies", []) if isinstance(x, dict)}
    if any((b, a) in target for a, b in pairs): issues.append("reverse_edge")
    graph = {node: [] for node in ids}
    for a, b in pairs:
        if a in ids and b in ids: graph[a].append(b)
    visiting, visited = set(), set()
    def visit(node: str) -> bool:
        if node in visiting: return True
        if node in visited: return False
        visiting.add(node)
        found = any(visit(child) for child in graph[node])
        visiting.remove(node); visited.add(node)
        return found
    if any(visit(node) for node in graph): issues.append("cycle")
    return sorted(set(issues))

def score_dependencies(answer: dict, reference: dict) -> tuple[float, dict[str, int]]:
    predicted = [x for x in answer.get("依赖", []) if isinstance(x, dict)]
    target = {(x.get("from"), x.get("to")) for x in reference.get("dependencies", []) if isinstance(x, dict)}
    matched, tp = set(), 0
    for item in predicted:
        pair = (item.get("from"), item.get("to"))
        if pair in target and pair not in matched: matched.add(pair); tp += 1
    fp, fn = len(predicted) - tp, len(target - matched)
    return f1(tp, fp, fn), {"dependency_tp": tp, "dependency_fp": fp, "dependency_fn": fn}

def score(task: dict, answer: dict | None) -> dict:
    if not isinstance(answer, dict):
        return {"parsed": False, "method_raw": None, "normalized_method": None, "method_valid": False, "method_hit": 0.0, "work_f1": None, "work_f1_lexical": None, "work_f1_semantic": None, "dependency_f1": None, "unscorable_reason": "parse_failed"}
    raw = answer.get("方法"); method = normalize_method(raw); methods = task.get("accept_methods", [])
    if method is None:
        return {"parsed": True, "method_raw": raw, "normalized_method": None, "method_valid": False, "method_hit": 0.0, "work_f1": None, "work_f1_lexical": None, "work_f1_semantic": None, "dependency_f1": None, "dependency_issues": [], "unscorable_reason": "invalid_method"}
    references = task.get("references", {})
    reference = references.get(method)
    reference_fallback = None
    if reference is None and method not in methods and references:
        # 方法名合法但本题不接受时仍评估工作/依赖，并显式记录回退原因。
        reference = next(iter(references.values()))
        reference_fallback = "method_not_accepted"
    if not isinstance(reference, dict):
        return {"parsed": True, "method_raw": raw, "normalized_method": method, "method_valid": True, "method_hit": float(method in methods), "work_f1": 0.0, "work_f1_lexical": 0.0, "work_f1_semantic": None, "dependency_f1": 0.0, "dependency_issues": [], "unscorable_reason": "missing_reference"}
    predicted = answer.get("工作", []); predicted = predicted if isinstance(predicted, list) else []
    tp, fp, fn = match_works(predicted, reference.get("atomic_works", []))
    dep_f1, dep_counts = score_dependencies(answer, reference)
    return {"parsed": True, "method_raw": raw, "normalized_method": method, "method_valid": True, "method_hit": float(method in methods), "reference_fallback": reference_fallback, "work_f1": f1(tp, fp, fn), "work_f1_lexical": f1(tp, fp, fn), "work_f1_semantic": None, "dependency_f1": dep_f1, "dependency_issues": dependency_issues(answer, reference), "work_tp": tp, "work_fp": fp, "work_fn": fn, **dep_counts}

def mean_scored(rows: list[dict], key: str) -> float | None:
    values = [row[key] for row in rows if row.get(key) is not None]
    return None if not values else sum(values) / len(values)

def self_test() -> None:
    task = {"accept_methods": ["OOSEM"], "references": {"OOSEM": {"atomic_works": [{"id": "W1", "内容": "定义需求", "读取": [], "产出": "需求表"}], "dependencies": []}}}
    good = score(task, {"方法": "OOSEM方法", "工作": [{"id": "W1", "内容": "定义需求", "读取": [], "产出": "需求表"}], "依赖": []})
    bad = score(task, {"方法": "基于模型事实的边界界定与分解法", "工作": [], "依赖": []})
    assert good["parsed"] and good["method_hit"] == 1 and good["work_f1"] == 1
    assert not bad["method_valid"] and bad["work_f1"] is None
    print("SELFTEST OK")

def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--self-test", action="store_true"); parser.add_argument("--tasks"); parser.add_argument("--answers"); parser.add_argument("--out"); args = parser.parse_args()
    if args.self_test: self_test(); return
    if not all((args.tasks, args.answers, args.out)): parser.error("--tasks、--answers、--out 必须同时提供")
    tasks = json.loads(Path(args.tasks).read_text(encoding="utf-8-sig")); answers = json.loads(Path(args.answers).read_text(encoding="utf-8-sig")); by_id = {x["id"]: x for x in answers}
    rows = [{"id": task["id"], **score(task, by_id.get(task["id"], {}).get("parsed"))} for task in tasks]
    summary = {"count": len(rows), "parsed_rate": sum(x["parsed"] for x in rows) / len(rows), "method_valid_rate": sum(x["method_valid"] for x in rows) / len(rows), "method_hit_rate": sum(x["method_hit"] for x in rows) / len(rows), "work_f1": mean_scored(rows, "work_f1"), "work_f1_all_zero_fill": sum(x["work_f1"] or 0 for x in rows) / len(rows), "dependency_f1": mean_scored(rows, "dependency_f1"), "dependency_f1_all_zero_fill": sum(x["dependency_f1"] or 0 for x in rows) / len(rows), "unscorable": {r: sum(x.get("unscorable_reason") == r for x in rows) for r in ("parse_failed", "invalid_method", "missing_reference")}, "reference_fallback_counts": {"method_not_accepted": sum(x.get("reference_fallback") == "method_not_accepted" for x in rows)}, "dependency_issue_counts": {i: sum(i in x.get("dependency_issues", []) for x in rows) for i in ("invalid_endpoint", "duplicate_edge", "reverse_edge", "cycle")}, "rows": rows}
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"); print(json.dumps(summary, ensure_ascii=False))

if __name__ == "__main__": main()
