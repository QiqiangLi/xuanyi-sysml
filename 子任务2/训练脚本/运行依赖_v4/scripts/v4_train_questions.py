"""One epoch of supervised LoRA training with equal loss coefficients per question."""
import json
import os
import random
import time
from pathlib import Path

import train_v4_bf16_io as base

SETTINGS = {k: v for k, v in base.FIXED.items() if k != "max_epochs"}
SETTINGS["bits"] = 4


def group_rows(rows):
    groups = {}
    system = None
    for row in rows:
        qid = row["id"]
        msgs = row["messages"]
        if not qid or [m["role"] for m in msgs] != ["system", "user", "assistant"]:
            raise ValueError(f"invalid question or conversation: {qid}")
        if system is None:
            system = msgs[0]["content"]
        if not system or system != msgs[0]["content"]:
            raise ValueError(f"system differs for {qid}")
        group = groups.setdefault(qid, [])
        if group and group[0]["messages"][:2] != msgs[:2]:
            raise ValueError(f"multiple prompts share {qid}")
        group.append(row)
    if not groups:
        raise ValueError("empty training data")
    for qid, group in groups.items():
        methods = [json.loads(r["messages"][-1]["content"])["方法"] for r in group]
        if len(set(methods)) != len(group):
            raise ValueError(f"duplicate method for {qid}")
        if any(r["sample_weight"] != 1 / len(group) for r in group):
            raise ValueError(f"expected 1/{len(group)} for {qid}")
    return groups


def question_batches(groups, epoch):
    order = list(groups)
    random.Random(42 + epoch).shuffle(order)
    return [order[start:start + 4] for start in range(0, len(order), 4)]


def supervised_tokens(tokenizer, row, limit):
    messages = row["messages"]
    prefix = base.token_ids(tokenizer, messages[:2], True)
    full = base.token_ids(tokenizer, messages, False)
    if full[:len(prefix)] != prefix or len(full) <= len(prefix):
        raise ValueError("assistant prefix mismatch: " + row["id"])
    if len(full) > limit:
        raise ValueError("training sample exceeds the context limit: " + row["id"])
    return full, len(prefix)


def run_binding(config, rows):
    for key, value in SETTINGS.items():
        if config.get(key) != value:
            raise ValueError(f"{key} must be {value}")
    if base.read(config["train_file"]) != rows:
        raise ValueError("training rows differ from the frozen file")
    training_sha = base.sha(config["train_file"])
    if config.get("train_sha256", training_sha) != training_sha:
        raise ValueError("training file digest differs from the configured digest")
    model = Path(config["model_path"])
    manifest = config["model_files"]
    actual = {p.relative_to(model).as_posix() for p in model.rglob("*") if p.is_file()}
    if not manifest or actual != set(manifest):
        raise ValueError("unexpected base model files")
    for name, digest in manifest.items():
        if base.sha(model / name) != digest:
            raise ValueError(f"base model changed: {name}")
    return {
        "training_sha256": training_sha,
        "base_model_manifest": manifest,
        "training_settings": {**SETTINGS, "max_length": config["max_length"],
                              "max_memory": config["max_memory"]},
        "engine_sha256": base.sha(Path(__file__)),
        "loader_sha256": base.sha(Path(base.__file__)),
    }


def restore_state(path, fingerprint, epoch, optimizer, names, versions, torch, np):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if (state["epoch"], state["run_fingerprint"], state["trainable_names"], state["versions"]) != (
            epoch - 1, fingerprint, names, versions):
        raise ValueError("checkpoint belongs to different training inputs or environment")
    optimizer.load_state_dict(state["optimizer"])
    for param, values in optimizer.state.items():
        for key, value in values.items():
            if key != "step" and torch.is_tensor(value):
                values[key] = value.to(param.device)
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"])
    if len(state["cuda_rng"]) != torch.cuda.device_count():
        raise ValueError("CUDA device count changed")
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["optimizer_steps"]


def train_epoch(config, rows, epoch, run_dir):
    """Train a single epoch on Linux GPUs; epoch admission/validation is the caller's job."""
    import fcntl
    if type(epoch) is not int or not 1 <= epoch <= 23:
        raise ValueError("invalid epoch (expected 1..23)")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("single process sharded training required")
    groups = group_rows(rows)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding = run_binding(config, rows)
        manifest = run_dir / "training_binding.json"
        if manifest.exists():
            if base.read(manifest) != binding:
                raise ValueError("training inputs, code or model changed")
        else:
            if epoch != 1:
                raise ValueError("missing first-epoch binding")
            base.write_new(manifest, binding)
        return _run(config, groups, epoch, run_dir, base.canonical(binding))


def _run(config, groups, epoch, run_dir, fingerprint):
    import torch
    import numpy as np
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with bf16 support required")
    cfg = dict(config, output_dir=str(run_dir))
    folder = run_dir / f"epoch_{epoch:03d}"
    complete = folder / "training_complete.json"
    if complete.exists():
        base.verify_checkpoint(cfg, epoch, fingerprint)
        result = base.read(complete)
        if result["run_fingerprint"] != fingerprint or result["epoch"] != epoch:
            raise ValueError("training result mismatch")
        return result
    previous = base.verify_checkpoint(cfg, epoch - 1, fingerprint) if epoch > 1 else None
    if folder.exists():
        # Another process cannot be using this directory while we hold the run lock.
        folder.rename(run_dir / f"{folder.name}.incomplete-{time.time_ns()}")
    folder.mkdir()
    batches = question_batches(groups, epoch)
    base.write_new(folder / "question_batches.json", batches)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    model, tokenizer = base.load_model(cfg, previous, training=True)
    model.train()
    base.write_new(folder / "io_dtype_audit.json", model._v4_io_dtype_audit)
    named = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    if not named or any("lora_" not in n for n,p in named):
        raise RuntimeError("expected only trainable LoRA parameters")
    names = [n for n,p in named]
    params = [p for n,p in named]
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"])
    versions = base.versions()
    steps = 0
    if previous:
        steps = restore_state(previous/"training_state.pt", fingerprint, epoch,
                              optimizer, names, versions, torch, np)
    device = model.get_input_embeddings().weight.device
    encoded = {}
    for qid, group in groups.items():
        encoded[qid] = [(row, *supervised_tokens(tokenizer, row, cfg["max_length"])) for row in group]
    optimizer.zero_grad(set_to_none=True)
    with (folder/"progress.jsonl").open("x", encoding="utf-8") as log:
        for batch_no, batch in enumerate(batches, 1):
            for qid in batch:
                for row, full, prefix_len in encoded[qid]:
                    ids = torch.tensor([full], device=device)
                    labels = ids.clone()
                    labels[:, :prefix_len] = -100
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels).loss
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"nonfinite loss for {qid}")
                    coefficient = row["sample_weight"] / 4
                    (loss * coefficient).backward()
                    record = {"epoch": epoch, "batch": batch_no, "id": qid,
                              "method": json.loads(row["messages"][-1]["content"])["方法"],
                              "loss": loss.detach().item(), "coefficient": coefficient}
                    log.write(json.dumps(record, ensure_ascii=False) + "\n")
                    log.flush()
                    del loss, ids, labels
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            steps += 1
    ck = folder/"checkpoint"
    ck.mkdir()
    model.save_pretrained(ck)
    tokenizer.save_pretrained(ck)
    torch.save({"epoch": epoch, "run_fingerprint": fingerprint,
                "optimizer": optimizer.state_dict(), "optimizer_steps": steps,
                "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                "versions": versions, "trainable_names": names}, ck/"training_state.pt")
    base.write_new(ck/"actual_lora_modules.json", list(model.targeted_module_names))
    base.write_new(ck/"checkpoint_manifest.json", {"epoch": epoch, "run_fingerprint": fingerprint,
                                                  "files": base.files_manifest(ck)})
    result = {"epoch": epoch, "status": "paused_for_validation", "checkpoint": str(ck),
              "run_fingerprint": fingerprint, "optimizer_steps": steps,
              "epoch_steps": len(batches), "questions": len(groups),
              "answers": sum(len(batch) for batch in groups.values())}
    base.write_new(complete, result)
    return result
