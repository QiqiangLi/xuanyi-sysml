"""Review frozen validation answers without regenerating them. Scores range from 0 to 1."""
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from epoch_validation_v4 import METHODS, NAME_PATTERN, generate_one, inspect_method


MAX_EPOCHS = 20
EXTRA_EPOCHS = 3
RUN_BINDING = "runner_binding_v4.json"
LEGACY_REFERENCE_DIGEST = "905454f260826771fe8caa2d87db3b5c8f38a6a9e732a83861534e79fc70e86a"


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def _root(run_dir):
    return Path(run_dir) / "validation"


def _check_reference(reference):
    if not isinstance(reference, dict):
        raise ValueError("each method needs a full reference")
    works = reference.get("工作", reference.get("atomic_works"))
    edges = reference.get("依赖", reference.get("dependencies"))
    if not isinstance(works, list) or not works or not isinstance(edges, list):
        raise ValueError("references must include work items and dependencies")


def validation_entries(spec):
    if isinstance(spec, (str, Path)):
        spec = _read(spec)
    items = spec["items"] if isinstance(spec, dict) else spec
    entry = {}
    covered = set()
    for row in items:
        q, prompt, refs = row["id"], row["prompt"], row["references"]
        if not isinstance(q, str) or not q.strip() or not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("invalid validation ID or prompt")
        if q in entry or not refs or set(refs)-set(METHODS):
            raise ValueError(f"duplicate ID or invalid reference methods: {q}")
        for ref in refs.values():
            _check_reference(ref)
        entry[q] = {"prompt": prompt, "references": refs}
        covered.update(refs)
    if covered != set(METHODS):
        raise ValueError("frozen references must cover seven methods")
    if len(entry) != 7:
        raise ValueError("expected seven validation questions")
    return entry


def freeze_validation(run_dir, spec):
    entry = validation_entries(spec)
    expected = _read(Path(run_dir) / RUN_BINDING)["validation_entries_sha256"]
    if _digest(entry) != expected:
        raise ValueError("validation differs from the run binding")
    path = _root(run_dir) / "frozen.json"
    if path.exists():
        _references(run_dir)
    else:
        _save(path, entry)
    return expected


def _references(run_dir):
    root = _root(run_dir)
    spec = _read(root / "frozen.json")
    binding = Path(run_dir) / RUN_BINDING
    if binding.is_file():
        expected = _read(binding)["validation_entries_sha256"]
    else:
        # Archived runs before per-run validation bindings.
        expected = LEGACY_REFERENCE_DIGEST
        for revision in sorted((root/"amendments").glob("*.json")):
            add = _read(revision)
            spec[add["id"]]["references"][add["method"]] = add["reference"]
    if _digest(spec) != expected:
        raise ValueError("effective validation differs from the frozen reference")
    return spec


def _answer_path(root, epoch, q):
    return root / f"epoch_{epoch:03d}" / (_digest(q) + ".json")


def _saved_record(path):
    row = _read(path)
    if _digest({k:v for k,v in row.items() if k!="answer_sha256"}) != row.get("answer_sha256"):
        raise ValueError("saved answer changed: " + str(path))
    return row


def validate_epoch(run_dir, epoch, checkpoint_path, cfg, system, generator=None):
    """Generate once in frozen order. generator(messages) is injectable for offline checks."""
    root = _root(run_dir)
    spec = _references(run_dir)
    ck = Path(checkpoint_path)
    mf = ck / "checkpoint_manifest.json"
    ckid = hashlib.sha256(mf.read_bytes()).hexdigest()
    folder = root / f"epoch_{epoch:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    model = None
    # OS releases this advisory lock if the process exits, including on interruption.
    from contextlib import ExitStack
    with ExitStack() as stack:
        lock = stack.enter_context((folder/".validation.lock").open("a+b"))
        if os.name=="posix":
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        else:
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        for q, item in spec.items():
            path = _answer_path(root, epoch, q)
            msgs = [{"role":"system","content":system},{"role":"user","content":item["prompt"]}]
            if path.exists():
                row = _saved_record(path)
                if (row["messages"],row["checkpoint_sha256"],row["id"],row["epoch"]) != (msgs,ckid,q,epoch):
                    raise ValueError("saved answer binding mismatch")
            else:
                if generator is None:
                    if model is None:
                        from train_v4_bf16_io import load_model
                        model, tokenizer = load_model(cfg, ck, training=False)
                    result = generate_one(model, tokenizer, msgs, max_input=4096, max_new=2048)
                else:
                    result = generator(msgs)
                if not isinstance(result.get("raw"),str) or type(result.get("truncated")) is not bool or result.get("input_truncated") is not False:
                    raise ValueError("missing generation evidence or truncated input")
                row = dict(result, id=q, epoch=epoch, messages=msgs, checkpoint_sha256=ckid)
                row["inspection"] = inspect_method(row["raw"])
                row["answer_sha256"] = _digest(row)
                _save(path, row)
            if row["truncated"]:
                return {"action":"stop_truncated","epoch":epoch,"id":q,"raw":row["raw"]}
    return {"action":"validated","epoch":epoch,"questions":len(spec)}


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"重复的 JSON 字段：{key}")
        result[key] = value
    return result


_DECLARATION = re.compile(
    r"(?:(?:我选择|我选用|本题选择|本题采用|采用)\s*|(?:主导方法|建模方法|方法)\s*[：:]\s*)"
    + r"(" + "|".join(re.escape(m) for m in METHODS) + r")(?:\s*作为主导方法)?[。.]?"
)


def read_answer(row, note=None):
    """Read the unchanged response once for the gate, comparison and scoring."""
    text = row["raw"].strip()
    first, _, rest = text.partition("\n")
    declaration = _DECLARATION.fullmatch(first.strip())
    lead = declaration.group(1) if declaration else None
    body = rest.strip() if lead else text
    flags = ["method_preface"] if lead else []
    lines = body.splitlines()
    if len(lines) >= 3 and lines[0].strip().lower() in ("```", "```json") and lines[-1].strip() == "```":
        flags.append("code_fence")
        body = "\n".join(lines[1:-1])
    try:
        answer = json.loads(body, object_pairs_hook=unique_fields)
    except ValueError:
        answer = None
    if not isinstance(answer, dict):
        answer = None
        flags.append("no_readable_json_object")
    elif "方法" not in answer:
        flags.append("missing_method_field")

    # For damaged JSON the scanner accepts only an explicit root-level field.
    if answer is not None:
        field = answer.get("方法")
    else:
        scan = inspect_method(body)
        field = scan["method_text"] if scan.get("name_pass") else None
    field = field.strip() if isinstance(field, str) and field.strip() else None
    noncanonical = field and field not in METHODS and NAME_PATTERN.search(field)
    if noncanonical or (lead and field and lead != field):
        resolved, chosen, source = False, None, "method_needs_review"
    elif field:
        resolved, chosen, source = True, field, "method_field"
    elif lead or text in METHODS:
        resolved, chosen, source = True, lead or text, "explicit_declaration"
    elif answer is not None and (answer.get("方法") is None or answer.get("方法") == ""):
        resolved, chosen, source = True, None, "no_selection"
    else:
        resolved, chosen, source = False, None, "needs_reading"

    if note and "chosen_method" in note:
        if note.get("answer_sha256") != row["answer_sha256"] or note.get("id", row["id"]) != row["id"]:
            raise ValueError("method reading does not match the question and original answer")
        reviewed = note["chosen_method"]
        if reviewed is not None and (not isinstance(reviewed, str) or not reviewed.strip()):
            raise ValueError("chosen_method must be the selected name or null")
        reviewed = reviewed.strip() if reviewed is not None else None
        if resolved and chosen is not None and chosen != reviewed:
            raise ValueError("review conflicts with an explicit method in the original answer")
        resolved, chosen, source = True, reviewed, "review"
    return {"answer": answer, "resolved": resolved, "chosen_method": chosen,
            "method_source": source, "format_issues": flags}


def review_archive(run_dir=None, supplement=None):
    """Merge the immutable per-epoch readings archived by the training runner."""
    sources = []
    if run_dir is not None:
        for path in sorted((Path(run_dir) / "review_versions").glob("*.json")):
            record = _read(path)
            if path.stem != _digest(record):
                raise ValueError(f"method review archive has changed: {path}")
            sources.append(record)
    if supplement is not None:
        sources.append(_read(supplement) if isinstance(supplement, (str, Path)) else supplement)
    merged = {}
    for record in sources:
        for epoch, questions in record.get("epochs", {}).items():
            notes = merged.setdefault(str(epoch), {})
            for qid, note in questions.items():
                if "chosen_method" not in note:
                    continue
                if (qid in notes and
                        (note["answer_sha256"], note["chosen_method"]) !=
                        (notes[qid]["answer_sha256"], notes[qid]["chosen_method"])):
                    raise ValueError(f"conflicting method readings: epoch {epoch}, {qid}")
                notes[qid] = note
    return merged


def _chosen_method(row, review):
    reading = read_answer(row, review)
    return reading["resolved"], reading["chosen_method"]


def decision(run_dir, completed_epoch, reviews=None):
    """Allow three more validated epochs after the first 7/7."""
    if type(completed_epoch) is not int or not 0 <= completed_epoch <= MAX_EPOCHS + EXTRA_EPOCHS:
        raise ValueError("expected completed epoch in 0..23")
    root = _root(run_dir)
    if not (root / "frozen.json").is_file():
        return {"action": "await_validation", "epoch": 1}
    spec = _references(run_dir)
    per_epoch = review_archive(run_dir, reviews)
    if completed_epoch == 0:
        return {"action": "train", "epoch": 1}

    first_pass = None
    for epoch in range(1, completed_epoch + 1):
        failed = []
        unread = []
        correct = 0
        for q, item in spec.items():
            path = _answer_path(root, epoch, q)
            if not path.exists():
                return {"action": "validate", "epoch": epoch}
            row = _saved_record(path)
            if row["id"] != q or row["epoch"] != epoch or row["messages"][-1]["content"] != item["prompt"]:
                raise ValueError("saved answer does not match validation question")
            if row["truncated"]:
                return {"action": "stop_truncated", "epoch": epoch, "id": q, "raw": row["raw"]}
            note = per_epoch.get(str(epoch), {}).get(q, {})
            resolved, chosen = _chosen_method(row, note)
            if not resolved:
                unread.append({"id": q, "answer_sha256": row["answer_sha256"], "raw": row["raw"]})
            elif chosen in item["references"]:
                correct += 1
            else:
                failed.append({"id": q, "method": chosen, "accepted": list(item["references"])})

        if first_pass is not None:
            if epoch == first_pass + EXTRA_EPOCHS:
                if completed_epoch != epoch:
                    raise ValueError("training continued past the final candidate")
                return {"action": "ready_to_score", "first_pass_epoch": first_pass,
                        "candidate_epochs": list(range(first_pass, epoch + 1))}
            continue
        if correct == len(spec):
            first_pass = epoch
        elif unread and not failed:
            return {"action": "inspect_originals", "epoch": epoch, "correct": correct, "unread": unread}
        elif epoch == MAX_EPOCHS:
            if completed_epoch != epoch:
                raise ValueError("training continued past the admission limit without a passing epoch")
            break
    if first_pass is not None:
        return {"action": "train", "epoch": completed_epoch + 1,
                "first_pass_epoch": first_pass, "target_epoch": first_pass + EXTRA_EPOCHS}
    summary = {"epoch": completed_epoch, "correct": correct, "questions": len(spec),
               "failed": failed, "unread": unread}
    if completed_epoch == MAX_EPOCHS:
        return {"action": "stop_20", **summary}
    return {"action": "train", "epoch": completed_epoch + 1, "validation": summary}
