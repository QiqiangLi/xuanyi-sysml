"""子任务2 v4 按题等权训练入口。最多二十轮等待达标，首次达标后续训三轮。"""
import argparse
import os
from contextlib import contextmanager
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
SUPPORT = PROJECT / "训练脚本" / "运行依赖_v4"
sys.path.insert(0, str(SUPPORT / "scripts"))
from train_v4_bf16_io import canonical, read, sha, verify_checkpoint, write_new
from v4_train_questions import group_rows, train_epoch
import v4_epoch_review as review


@contextmanager
def exclusive_run(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "runner.lock").open("a+b") as lock:
        if sys.platform == "win32":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


VALIDATION = PROJECT / "验证集" / "验证集_v4.json"


def load_inputs():
    config_file = SUPPORT / "config" / "train_v4_questions.json"
    cfg = json.loads(config_file.read_bytes())
    train_file = PROJECT / "训练集" / "训练集_v4.json"
    if sha(train_file) != cfg["train_sha256"]:
        raise ValueError("训练集与本轮冻结指纹不符")
    cfg["train_file"] = str(train_file)
    rows = json.loads(train_file.read_bytes())
    group_rows(rows)
    references = review.validation_entries(read(VALIDATION))
    prompts = {row["messages"][1]["content"].strip() for row in rows}
    if any(item["prompt"].strip() in prompts for item in references.values()):
        raise ValueError("验证集与训练集出现完全相同的题面")
    binding = {"config":sha(config_file), "training":cfg["train_sha256"],
               "validation":sha(VALIDATION),
               "validation_entries_sha256":canonical(references),
               "entry":sha(Path(__file__)), "scripts":{}}
    for name in ("v4_train_questions.py", "v4_epoch_review.py",
                 "train_v4_bf16_io.py", "epoch_validation_v4.py"):
        binding["scripts"][name] = sha(SUPPORT / "scripts" / name)
    return cfg, rows, binding


def completed_epochs(directory):
    numbers = sorted(int(p.parent.name.split("_")[1])
                     for p in directory.glob("epoch_[0-9][0-9][0-9]/training_complete.json"))
    if numbers != list(range(1, len(numbers) + 1)):
        raise ValueError("训练轮次不连续")
    return len(numbers)


def emit(result):
    print(json.dumps(result, ensure_ascii=False, default=str), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check","run","status","freeze"])
    parser.add_argument("--run-dir", type=Path,
                        default=PROJECT / "生成结果" / "v4_按题等权重训_20261119")
    parser.add_argument("--validation", type=Path, default=VALIDATION)
    parser.add_argument("--reviews", type=Path, help="按原答指纹记录 Codex 从原答识别的主导方法")
    args = parser.parse_args()
    cfg, rows, binding = load_inputs()
    if args.command == "check":
        questions = len({row["id"] for row in rows})
        emit({"questions":questions,"samples":len(rows),
              "updates_per_epoch":(questions + cfg["accum"] - 1) // cfg["accum"],"binding":binding})
        return
    directory = args.run_dir.resolve()
    with exclusive_run(directory):
        manifest = directory / review.RUN_BINDING
        if not manifest.exists() and any(p.name != "runner.lock" for p in directory.iterdir()):
            raise ValueError("新训练需要独立运行目录，已有运行记录不能混用")
        if manifest.exists():
            if read(manifest) != binding:
                raise ValueError("训练数据、超参数或代码与本次运行记录不符")
        elif args.command in {"run", "freeze"}:
            write_new(manifest, binding)
        else:
            raise ValueError("训练尚未启动")
        if args.command == "freeze":
            if sha(args.validation) != binding["validation"]:
                raise ValueError("验证集与本轮绑定文件不符")
            emit(review.freeze_validation(directory, read(args.validation)))
            return
        reviews = None
        if args.reviews:
            reviews = read(args.reviews)
            archive = directory / "review_versions"
            archive.mkdir(exist_ok=True)
            receipt = archive / (canonical(reviews) + ".json")
            if not receipt.exists():
                write_new(receipt,reviews)
        while True:
            done = completed_epochs(directory)
            state = review.decision(directory, completed_epoch=done, reviews=reviews)
            emit(state)
            if args.command == "status":
                return
            if state["action"] == "train":
                epoch = state["epoch"]
                if epoch != done + 1 or not 1 <= epoch <= review.MAX_EPOCHS + review.EXTRA_EPOCHS:
                    raise ValueError("下一轮与已完成的检查点不一致")
                emit(train_epoch(cfg,rows,epoch,directory))
            elif state["action"] == "validate":
                epoch=state["epoch"]
                fingerprint = canonical(read(directory / "training_binding.json"))
                ck=verify_checkpoint(dict(cfg,output_dir=str(directory)),epoch,fingerprint)
                emit(review.validate_epoch(directory,epoch,ck,cfg,rows[0]["messages"][0]["content"]))
            else:
                return
            # 让本阶段的 CUDA 上下文退出，再加载下一阶段的模型。
            os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])


if __name__ == "__main__":
    main()
