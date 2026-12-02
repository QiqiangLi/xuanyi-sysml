"""用独立评分模型给出的语义对应关系，计算一轮冻结验证集的 F1。"""

import argparse
import hashlib
import sys
import json
import os
import tempfile
from collections import Counter
from fractions import Fraction
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1] / "训练脚本" / "运行依赖_v4" / "scripts"
sys.path.insert(0, str(SCRIPTS))
import evaluation_contract_v4 as contract
from v4_epoch_review import read_answer, review_archive, unique_fields


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_fields)


def indexed(rows):
    result = {}
    for row in rows:
        key = row["id"]
        if not isinstance(key, str) or not key.strip() or key in result:
            raise ValueError(f"题号或工作编号为空或重复：{key}")
        result[key] = row
    return result


def require_same(actual, expected, label):
    actual, expected = set(actual), set(expected)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"{label}不一致，缺少 {missing}，多出 {extra}")


def parse_answer(text):
    return read_answer({"raw": text})["answer"]


def readable_output(value):
    return isinstance(value, str) or (
        isinstance(value, list) and bool(value)
        and all(isinstance(item, str) and item.strip() for item in value)
    )


def inventories(answer):
    """工作按原编号寻址，依赖按原答/参考中出现的顺序编号，保留端点和产物。"""
    works, edges = answer.get("工作"), answer.get("依赖")
    if not isinstance(works, list) or not isinstance(edges, list):
        raise ValueError("工作与依赖须能识别为列表")
    for w in works:
        if (not isinstance(w, dict) or not isinstance(w.get("id"), str)
                or not isinstance(w.get("内容"), str) or not readable_output(w.get("产出"))
                or not isinstance(w.get("读取"), list)):
            raise ValueError("工作缺少可识别的编号、内容、读取或产出")
    for edge in edges:
        if not isinstance(edge, dict) or (not all(isinstance(edge.get(k), str) for k in ("from", "to")) or not readable_output(edge.get("产出"))):
            raise ValueError("依赖缺少可识别的端点或产出")
    return {"work": indexed(works),
            "dependencies": {f"E{i}": edge for i, edge in enumerate(edges, 1)}}


def work_contributions(inventory, splits):
    """Expand only reviewer-identified independent contributions, preserving source evidence."""
    if not isinstance(splits, dict) or set(splits) - set(inventory):
        raise ValueError("拆分记录含未知工作编号或类型错误")
    result = {}
    for wid, item in inventory.items():
        if wid not in splits:
            result[wid] = item
            continue
        excerpts = splits[wid]
        if not isinstance(excerpts, list) or len(excerpts) < 2:
            raise ValueError(f"{wid}：拆分至少需要两条独立原文依据")
        outputs = item["产出"]
        fields = [item["内容"], *item["读取"], *(outputs if isinstance(outputs, list) else [outputs])]
        seen = set()
        for index, quote in enumerate(excerpts, 1):
            if not isinstance(quote, str) or not quote.strip() or quote in seen:
                raise ValueError(f"{wid}：拆分依据为空或重复")
            if not any(isinstance(field, str) and quote in field for field in fields):
                raise ValueError(f"{wid}：拆分依据并非原文：{quote}")
            seen.add(quote)
            key = f"{wid}#{index}"
            if key in inventory or key in result:
                raise ValueError(f"拆分编号冲突：{key}")
            result[key] = {**item, "原工作编号": wid, "贡献原文": quote}
    return result


def score_matches(groups, pred, ref):
    if not isinstance(groups, list):
        raise ValueError("语义匹配须为列表")
    counts = {"tp": 0, "fp": 0, "fn": 0}
    used_pred, used_ref = [], []
    evidence = []
    for group in groups:
        a, b, reason = group["pred"], group["ref"], group["reason"]
        if (not isinstance(a, list) or not isinstance(b, list)
                or not isinstance(reason, str) or not reason.strip()):
            raise ValueError("每组须给出双方编号列表和语义依据")
        if not a and not b:
            raise ValueError("空匹配")
        if a and b:
            if min(len(a), len(b)) != 1:
                raise ValueError("双侧均包含多项，请拆为独立贡献后匹配")
            kind = "tp"
        else:
            if len(a) + len(b) != 1:
                raise ValueError("未匹配项须逐个说明原因")
            kind = "fp" if a else "fn"
        counts[kind] += 1
        used_pred.extend(a)
        used_ref.extend(b)
        evidence.append({"kind": kind, "pred": {k: pred[k] for k in a},
                         "ref": {k: ref[k] for k in b}, "reason": reason})
    for seen, inventory in ((used_pred, pred), (used_ref, ref)):
        if len(seen) != len(set(seen)):
            raise ValueError("同一个原始编号被重复计入匹配")
        require_same(seen, inventory, "匹配覆盖")
    denominator = 2 * counts["tp"] + counts["fp"] + counts["fn"]
    f1 = Fraction(2 * counts["tp"], denominator) if denominator else None
    report = dict(counts, f1=float(f1) if f1 is not None else None,
                  f1_exact=str(f1) if f1 is not None else None, evidence=evidence)
    return report, f1


def formal_contract():
    return contract


def formal_inputs(questions, runs):
    """Read the native formal runs.json. Matches use the exported response_sha256."""
    c = formal_contract()
    c.validate_questions(questions)
    by_id = indexed(runs)
    require_same(by_id, (q["id"] for q in questions), "正式原答题号")
    if not by_id:
        raise ValueError("没有正式原答")
    first = next(iter(by_id.values()))
    c.validate_run(first)
    identity = first["model_identity"]
    if not isinstance(identity, dict) or identity.get("kind") not in ("base", "adapter"):
        raise ValueError("正式原答缺少模型身份")
    system = first["messages"][0]["content"]
    for q in questions:
        run = c.validate_run(by_id[q["id"]])
        if (run["model_identity"] != identity
                or run["generation_fingerprint"] != first["generation_fingerprint"]
                or run["messages"] != [{"role": "system", "content": system},
                                       {"role": "user", "content": q["prompt"]}]):
            raise ValueError(f"{q['id']}：模型、设置或题面不一致")
        if run["status"] not in ("generated", "generation_error"):
            raise ValueError(f"{q['id']}：正式原答状态未知")
    return by_id, identity


def score_question(q, row, match, method_review=None):
    refs = q["references"]
    if row["messages"][-1] != {"role": "user", "content": q["prompt"]}:
        raise ValueError("原答题面与冻结题面不一致")
    formal = "response" in row and "raw" not in row
    if formal:
        formal_contract().validate_run(row)
        row = dict(row, raw=row["response"], answer_sha256=row["response_sha256"])
    elif row["answer_sha256"] != digest({k: v for k, v in row.items() if k != "answer_sha256"}):
        raise ValueError("原答指纹不符")
    ref_hash = digest(refs)
    if row.get("id") != q["id"]:
        raise ValueError("原答与参考题号不一致")
    reading = read_answer(row, method_review)
    answer, method = reading["answer"], reading["chosen_method"]
    result = {"id": q["id"], "prompt": q["prompt"], "raw": row["raw"],
              "answer_sha256": row["answer_sha256"], "reference_sha256": ref_hash,
              "chosen_method": method, "reference_methods": list(refs),
              "method_source": reading["method_source"], "format_issues": reading["format_issues"],
              "method_score": None, "work": None, "dependencies": None,
              "score": None, "score_exact": None}
    if formal and row["status"] == "generation_error":
        result.update(status="generation_error", reason=row.get("error"))
        return result
    if row["truncated"] or row["input_truncated"]:
        result["status"] = "truncated"
        return result
    if not reading["resolved"]:
        result["status"] = "method_unresolved"
        return result
    result["method_score"] = int(method in refs)
    if answer is None:
        result["status"] = "answer_structure_unavailable"
        return result
    try:
        pred = inventories(answer)
    except ValueError as exc:
        result.update(status="answer_structure_unavailable", reason=str(exc))
        return result
    for label, items in (("work", pred["work"]), ("dependency", pred["dependencies"])):
        if any(isinstance(item["产出"], list) for item in items.values()):
            result["format_issues"].append(label + "_output_as_list")
    if match is None:
        raise ValueError("缺少独立评分模型的语义匹配")
    reference_method = match.get("comparison_method", method)
    if result["method_score"]:
        if reference_method != method:
            raise ValueError("方法命中时应使用所选方法的冻结参考")
    else:
        reason = match.get("comparison_reason")
        if reference_method not in refs or not isinstance(reason, str) or not reason.strip():
            raise ValueError("方法未命中时须指出与原答路线最贴近的冻结参考，并记录选择依据")
        result.update(comparison_method=reference_method, comparison_reason=reason)
    reference = inventories(refs[reference_method])
    if match["answer_sha256"] != row["answer_sha256"] or match["reference_sha256"] != ref_hash:
        raise ValueError("匹配记录与原答或冻结参考的指纹不符")
    splits = match.get("work_splits", {"pred": {}, "ref": {}})
    require_same(splits, ("pred", "ref"), "工作拆分两侧")
    work, w = score_matches(match["work"], work_contributions(pred["work"], splits["pred"]),
                            work_contributions(reference["work"], splits["ref"]))
    deps, d = score_matches(match["dependencies"], pred["dependencies"], reference["dependencies"])
    result.update(work=work, dependencies=deps)
    if w is None or d is None:
        result["status"] = "metric_na"
        return result
    total = (result["method_score"] + w + d) / 3
    result.update(status="scored", score=float(total), score_exact=str(total))
    return result


def mean(values):
    return float(sum(values) / len(values)) if values else None


def evaluate(reference_path, answers_path, matches_path, reviews_path=None):
    source = read(reference_path)
    formal = isinstance(source, list)
    model_info = {}
    if formal:
        questions = indexed(source)
        if not answers_path.is_file():
            raise ValueError("正式测试请传入生成脚本导出的 runs.json")
        answers, identity = formal_inputs(source, read(answers_path))
        versions = {q["reference_version"] for q in source}
        if len(versions) != 1:
            raise ValueError("正式测试参考版本不一致")
        version = versions.pop()
        model_info = {"model_identity": identity}
    else:
        questions = indexed(source["items"])
        version = source.get("version")
        if answers_path.is_file():
            bundle = read(answers_path)
            answers = indexed(item["原答记录"] for item in bundle["题目"])
        else:
            answers = indexed(read(f) for f in sorted(answers_path.glob("*.json")))
    require_same(answers, questions, "原答题号")
    if not answers:
        raise ValueError("没有原答")
    if not formal:
        epochs = {r["epoch"] for r in answers.values()}
        checkpoints = {r["checkpoint_sha256"] for r in answers.values()}
        if len(epochs) != 1 or len(checkpoints) != 1:
            raise ValueError("输入混有不同轮次或检查点")
        model_info = {"epoch": epochs.pop(), "checkpoint_sha256": checkpoints.pop()}
    additional = read(reviews_path) if reviews_path is not None else {}
    if formal:
        notes = additional.get("questions", {})
        if set(notes) - set(questions):
            raise ValueError("正式识读回执包含非本次测试的题号")
    else:
        run_dir = None
        if answers_path.is_dir() and answers_path.parent.name == "validation":
            run_dir = answers_path.parent.parent
        notes = review_archive(run_dir, additional).get(str(model_info["epoch"]), {})
    receipts = read(matches_path)
    judge = receipts["judge"]
    if not isinstance(judge, str) or not judge.strip():
        raise ValueError("请注明执行语义匹配的评分模型")
    matches = receipts["questions"]
    results = []
    for qid, q in questions.items():
        try:
            results.append(score_question(q, answers[qid], matches.get(qid), notes.get(qid)))
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"{qid}：{exc}") from exc
    require_same(matches, (r["id"] for r in results if r["work"] is not None), "已使用的语义匹配题号")
    totals = [Fraction(r["score_exact"]) for r in results if r["score_exact"] is not None]
    methods = [r["method_score"] for r in results if r["method_score"] is not None]
    macro = {"questions": len(results), "scored_questions": len(totals),
             "score": mean(totals) if len(totals) == len(results) else None,
             "score_exact": str(sum(totals) / len(totals)) if len(totals) == len(results) else None,
             "method_correct": sum(methods), "method_comparable": len(methods),
             "method_accuracy": mean(methods)}
    for dimension in ("work", "dependencies"):
        scores = [Fraction(r[dimension]["f1_exact"]) for r in results
                  if r[dimension] is not None and r[dimension]["f1_exact"] is not None]
        macro[dimension + "_comparable"] = len(scores)
        macro[dimension + "_f1_on_comparable"] = mean(scores)
    return {**model_info, "reference_version": version,
            "reference_file_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
            "judge": judge, "matches_sha256": digest(receipts),
            "status_counts": dict(Counter(r["status"] for r in results)),
            "format_issue_counts": dict(Counter(issue for r in results for issue in r["format_issues"])),
            "macro": macro,
            "questions": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "answers", "matches", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--reviews", type=Path, help="验证可传按轮次归档的识读回执；正式测试传以 questions 按题号索引的回执。每条含 answer_sha256、chosen_method。")
    args = parser.parse_args()
    inputs = [args.reference, args.matches]
    if args.reviews:
        inputs.append(args.reviews)
    if args.answers.is_file():
        inputs.append(args.answers)
    else:
        inputs.extend(args.answers.glob("*.json"))
        if args.output.resolve().parent == args.answers.resolve() and args.output.suffix.lower() == ".json":
            parser.error("报告须保存到原答目录以外，以便原答目录可重复使用")
    if any(args.output.resolve() == f.resolve() or
           (args.output.exists() and f.exists() and args.output.samefile(f)) for f in inputs):
        parser.error("输出文件与输入文件重合")
    report = evaluate(args.reference, args.answers, args.matches, args.reviews)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=args.output.parent, encoding="utf-8", delete=False) as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(f.name, args.output)
    print(json.dumps(report["macro"], ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
