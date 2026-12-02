#!/usr/bin/env python3
"""v2 兼容重建版训练入口。旧脚本未随结果目录保存，按旧路径和旧 schema 重建。v3 请使用训练脚本_v3.py。"""
from __future__ import annotations
import argparse, hashlib, json, random
from pathlib import Path
ROOT = Path(__file__).parents[1]
DEFAULT_DATA = ROOT / "训练集" / "训练集_v2.json"
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
def validate_answer(answer: dict) -> None:
    if not isinstance(answer, dict) or not isinstance(answer.get("方法"), str):
        raise ValueError("旧 v2 答案必须包含方法")
    if not isinstance(answer.get("工作"), list) or not answer["工作"]:
        raise ValueError("旧 v2 工作必须是非空数组")
    ids = [x.get("id") for x in answer["工作"] if isinstance(x, dict)]
    if ids != [f"W{i}" for i in range(1, len(ids) + 1)]:
        raise ValueError("工作 ID 必须从 W1 连续生成")
    if not isinstance(answer.get("依赖", []), list):
        raise ValueError("依赖必须是数组")
def load_rows(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: 训练集必须是非空数组")
    system = None
    for row in rows:
        messages = row.get("messages")
        if [m.get("role") for m in messages or []] != ["system", "user", "assistant"]:
            raise ValueError(f"{row.get('id')}: messages 角色错误")
        current = messages[0]["content"]
        system = current if system is None else system
        if current != system:
            raise ValueError(f"{row.get('id')}: system prompt 不一致")
        validate_answer(json.loads(messages[2]["content"]))
    return rows
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "train"))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=8e-5)
    args = parser.parse_args()
    rows = load_rows(args.data)
    if args.command == "check":
        print(json.dumps({"count": len(rows), "data_sha256": sha256(args.data), "schema": "v2"}, ensure_ascii=False))
        return
    if not args.model or not args.out:
        parser.error("train 必须提供 --model 和 --out")
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DataCollatorForLanguageModeling, Trainer, TrainingArguments
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map="auto")
    model = prepare_model_for_kbit_training(model)
    targets = [x for x in ("q_proj", "v_proj") if any(x in n for n, _ in model.named_modules())] or "all-linear"
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=targets, task_type="CAUSAL_LM"))
    raw = Dataset.from_list(rows)
    def encode(row: dict) -> dict:
        text = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
        encoded = tokenizer(text, truncation=True, max_length=4096)
        encoded["labels"] = encoded["input_ids"].copy()
        return encoded
    dataset = raw.map(encode, remove_columns=raw.column_names)
    training = TrainingArguments(output_dir=str(args.out), num_train_epochs=args.epochs, learning_rate=args.learning_rate, per_device_train_batch_size=1, gradient_accumulation_steps=4, logging_steps=1, save_strategy="epoch", report_to="none", bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(), fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported())
    Trainer(model=model, args=training, train_dataset=dataset, data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False)).train()
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    (args.out / "v2_manifest.json").write_text(json.dumps({"schema": "v2", "data_sha256": sha256(args.data), "script_sha256": sha256(Path(__file__)), "model": args.model, "entry": "default"}, ensure_ascii=False, indent=2), encoding="utf-8")
if __name__ == "__main__":
    main()

