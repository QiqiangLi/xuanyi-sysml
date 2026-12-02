#!/usr/bin/env python3
"""v2 兼容重建版批量生成入口。v3 优化请使用批量生成_v3.py。"""
from __future__ import annotations
import argparse, json, os, tempfile
from pathlib import Path
ROOT = Path(__file__).parents[1]
DEFAULT_DATA = ROOT / "测试集" / "测试集_v2.json"
DEFAULT_TRAIN_DATA = ROOT / "训练集" / "训练集_v2.json"
def atomic_write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)
def extract_json(text: str):
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{": depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    value = json.loads(text[start:i + 1])
                    return value if isinstance(value, dict) else None
                except json.JSONDecodeError:
                    return None
    return None
def validate_answer(value) -> list[str]:
    if not isinstance(value, dict) or not isinstance(value.get("方法"), str):
        return ["missing_method"]
    works = value.get("工作")
    if not isinstance(works, list) or not works:
        return ["empty_works"]
    ids = [x.get("id") for x in works if isinstance(x, dict)]
    issues = [] if ids == [f"W{i}" for i in range(1, len(ids) + 1)] else ["invalid_work_ids"]
    if not isinstance(value.get("依赖", []), list):
        issues.append("dependencies_not_array")
    return issues
def load_rows(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: 测试集必须是非空数组")
    for row in rows:
        if not isinstance(row.get("prompt"), str):
            raise ValueError(f"{row.get('id')}: v2 测试条目缺少 prompt")
    return rows
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--train-data", type=Path, default=DEFAULT_TRAIN_DATA)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    rows = load_rows(args.data)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map="auto")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
    model.eval()
    records = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else []
    done = {x.get("id") for x in records}
    device = model.get_input_embeddings().weight.device
    for row in rows:
        if row["id"] in done: continue
        prompt = row["prompt"]
        batch = tokenizer(prompt, return_tensors="pt", truncation=False)
        input_len = batch["input_ids"].shape[-1]
        if input_len > args.max_input_tokens:
            records.append({"id": row["id"], "raw": "", "parsed": None, "parsed_ok": False, "truncated": False, "error": "input_too_long"})
            atomic_write(args.out, records)
            continue
        batch = {k: v.to(device) for k, v in batch.items()}
        try:
            with torch.inference_mode():
                generated = model.generate(**batch, max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1, use_cache=True, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
            raw = tokenizer.decode(generated[0, input_len:], skip_special_tokens=True)
            parsed = extract_json(raw)
            issues = validate_answer(parsed)
            records.append({"id": row["id"], "raw": raw, "parsed": parsed, "parsed_ok": parsed is not None and not issues, "schema_issues": issues, "truncated": generated.shape[-1] - input_len >= args.max_new_tokens, "input_tokens": input_len, "output_tokens": generated.shape[-1] - input_len})
        except Exception as exc:
            records.append({"id": row["id"], "raw": "", "parsed": None, "parsed_ok": False, "truncated": False, "error": f"{type(exc).__name__}: {exc}"})
        atomic_write(args.out, records)
    print(json.dumps({"count": len(records), "parsed": sum(x.get("parsed_ok", False) for x in records), "data": str(args.data), "schema": "v2"}, ensure_ascii=False))
if __name__ == "__main__":
    main()

