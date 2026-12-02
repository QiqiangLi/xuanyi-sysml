#!/usr/bin/env python3
"""用 8bit 基模或 LoRA 适配器生成自主规划答案。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).parents[1]
DATA = ROOT / "测试集及参考答案" / "测试集_v2.json"
TRAIN_DATA = ROOT / "训练集" / "训练集_v2.json"


def extract_json(text: str) -> dict | None:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    quoted = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    value = json.loads(text[start:index + 1])
                except json.JSONDecodeError:
                    return None
                return value if isinstance(value, dict) else None
    return None


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--out", required=True)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--train-data", type=Path, default=TRAIN_DATA)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    rows = json.loads(args.data.read_text(encoding="utf-8-sig"))
    train_rows = json.loads(args.train_data.read_text(encoding="utf-8-sig"))
    system_prompt = train_rows[0]["messages"][0]["content"]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        quantization_config=BitsAndBytesConfig(load_in_8bit=True),
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    output = Path(args.out)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []

    for row in rows:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": row["prompt"]},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        batch = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        device = next(model.parameters()).device
        batch = {key: value.to(device) for key, value in batch.items()}
        input_length = batch["input_ids"].shape[-1]
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            generated = model.generate(
                **batch,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.pad_token_id,
            )
        raw = tokenizer.decode(generated[0, input_length:], skip_special_tokens=True)
        parsed = extract_json(raw)
        record = {
            "id": row["id"],
            "raw": raw,
            "parsed": parsed,
            "parsed_ok": parsed is not None,
            "truncated": generated.shape[-1] - input_length >= args.max_new_tokens,
        }
        records.append(record)
        output.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "count": len(records),
        "parsed": sum(item["parsed_ok"] for item in records),
        "truncated": sum(item["truncated"] for item in records),
        "answers_sha256": sha256(output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
