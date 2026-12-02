#!/usr/bin/env python3
"""子任务2自主生成训练入口，正式量化固定为 8bit。"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

DATA_FILE = Path(__file__).parents[1] / "训练集" / "训练集_v2.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("训练集必须是非空数组")
    for row in rows:
        messages = row.get("messages")
        if [m.get("role") for m in messages or []] != ["system", "user", "assistant"]:
            raise ValueError(f"{row.get('id')}: messages 角色错误")
        answer = json.loads(messages[2]["content"])
        if set(answer) != {"方法", "工作", "依赖"}:
            raise ValueError(f"{row.get('id')}: 输出字段错误")
        if not isinstance(answer["工作"], list) or not isinstance(answer["依赖"], list):
            raise ValueError(f"{row.get('id')}: 工作或依赖不是数组")
    return rows


def check() -> None:
    rows = load_rows(DATA_FILE)
    system = rows[0]["messages"][0]["content"]
    if any(row["messages"][0]["content"] != system for row in rows):
        raise ValueError("训练集内部 system 提示不一致")
    print(json.dumps({
        "status": "ok",
        "rows": len(rows),
        "data_sha256": sha256(DATA_FILE),
        "system_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(),
        "bits": 8,
        "entry": "default",
    }, ensure_ascii=False))


def train(args: argparse.Namespace) -> None:
    check()
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    rows = load_rows(DATA_FILE)
    system = rows[0]["messages"][0]["content"]
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"输出目录已存在: {out}")
    out.mkdir(parents=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        quantization_config=quant,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "20GiB", 1: "20GiB", "cpu": "64GiB"},
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    lora = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj", "in_proj_qkv", "out_proj"],
    )
    model = get_peft_model(model, lora)
    model.train()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=args.lr
    )
    device = next(p for p in model.parameters() if p.requires_grad).device
    progress = out / "progress.jsonl"
    started = time.monotonic()
    optimizer.zero_grad(set_to_none=True)

    for index, row in enumerate(rows, 1):
        messages = row["messages"]
        prefix = tokenizer.apply_chat_template(
            messages[:2], tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
        full = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False, enable_thinking=False
        )
        if hasattr(prefix, "keys"):
            prefix = prefix["input_ids"]
        if hasattr(full, "keys"):
            full = full["input_ids"]
        if len(full) > args.max_length:
            raise ValueError(f"{row['id']}: token 长度 {len(full)} 超过上限")
        input_ids = torch.tensor([full], device=device)
        labels = input_ids.clone()
        labels[:, :len(prefix)] = -100
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = model(input_ids=input_ids, labels=labels).loss
        if not torch.isfinite(loss):
            raise FloatingPointError(row["id"])
        (loss / args.accum).backward()
        if index % args.accum == 0 or index == len(rows):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        with progress.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "example": index,
                "id": row["id"],
                "loss": float(loss.detach().cpu()),
            }, ensure_ascii=False) + "\n")
        del loss, input_ids, labels
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    model.save_pretrained(out / "adapter-final")
    tokenizer.save_pretrained(out / "adapter-final")
    (out / "train.json").write_text(json.dumps({
        "status": "complete",
        "rows": len(rows),
        "epochs": args.epochs,
        "seed": args.seed,
        "lr": args.lr,
        "accum": args.accum,
        "max_length": args.max_length,
        "bits": 8,
        "entry": "default",
        "data_sha256": sha256(DATA_FILE),
        "system_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(),
        "seconds": round(time.monotonic() - started, 2),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    train_parser = sub.add_parser("train")
    train_parser.add_argument("--model", required=True)
    train_parser.add_argument("--out", required=True)
    train_parser.add_argument("--epochs", type=int, default=1)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--lr", type=float, default=8e-5)
    train_parser.add_argument("--accum", type=int, default=4)
    train_parser.add_argument("--max-length", type=int, default=4096)
    args = parser.parse_args()
    if args.command == "check":
        check()
    else:
        train(args)


if __name__ == "__main__":
    main()
