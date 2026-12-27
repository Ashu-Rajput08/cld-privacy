"""Training-only changes, preserving Phase 5 files and frozen holdouts."""
from collections import Counter
import hashlib
import json
import random
import re
from zipfile import ZipFile, ZIP_DEFLATED
from transformers import XLMRobertaTokenizerFast
from prepare_dataset import DEST, TOKENIZER
from generate_synthetic import DATA, LANGS
from sources import masked, normalized_values, align
from balance import assign_weights
from audit_dataset import check_balance
from contrast_examples import CASES, example

OUT = DEST.parent/"phase7"


def repair(row, stats):
    if row["source"] != "maskara":
        return True
    for span in row["entities"]:
        if span["label"]!="API_KEY":
            continue
        prefix = row["text"][:span["start"]].strip().casefold()
        value = row["text"][span["start"]:span["end"]].casefold()
        if value.startswith("bearer "):
            # Includes duplicate schemes and conflicting field names.
            stats["excluded_bearer_in_value"] += 1
            return False
        if prefix in ("authorization: bearer","token:"):
            span["label"] = "ACCESS_TOKEN"
            stats["relabeled_token"] += 1
    return True


def normalized(row):
    return " ".join(row["text"].casefold().split())


def exclusion_keys(original):
    blocked, patterns, seen = set(), set(), set()
    for name in ("validation","test"):
        raw = (DEST/f"{name}.jsonl").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==original[name]["sha256"]
        # Holdouts supply exclusion keys only. No scoring or training on test rows.
        for line in raw.splitlines():
            row = json.loads(line)
            blocked.update(normalized_values(row))
            patterns.add(masked(row))
            seen.add(normalized(row))
    return blocked, patterns, seen


def build():
    rng = random.Random(714)
    tok = XLMRobertaTokenizerFast.from_pretrained(TOKENIZER,local_files_only=True)
    original = json.loads((DATA/"audits/phase5_audit.json").read_text())
    blocked, patterns, seen = exclusion_keys(original)
    raw = (DEST/"train.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==original["train"]["sha256"]
    stats = Counter()
    train = [r for r in map(json.loads,raw.splitlines()) if repair(r,stats)]
    seen.update(map(normalized,train))
    extra = []
    for lang in LANGS:
        for case in range(len(CASES)):
            accepted = 0
            for _ in range(30):
                candidates = [example(rng,lang,case) for _ in range(128)]
                batch = tok([r["text"] for r in candidates],return_offsets_mapping=True)
                for row,ids,offsets in zip(candidates,batch.input_ids,batch.offset_mapping):
                    context = masked(row)
                    if lang in ("hi","mixed") and not re.search("[\u0900-\u097f]",context):
                        continue
                    if lang=="mixed" and not re.search("[a-zA-Z]",context):
                        continue
                    key = normalized(row)
                    if key in seen or masked(row) in patterns or normalized_values(row)&blocked:
                        continue
                    if align(row,ids,offsets,tok.unk_token_id):
                        continue
                    seen.add(key)
                    extra.append(row)
                    accepted += 1
                    if accepted==100:
                        break
                if accepted==100:
                    break
            assert accepted==100,(lang,case,accepted)
    train.extend(extra)
    rng.shuffle(train)
    finish(train, extra, stats, tok, original, blocked, patterns)


def finish(train, extra, stats, tok, original, blocked, patterns, challenge=None):
    phase = "phase7" if challenge is None else "phase71"
    folder = OUT.parent/phase
    audit_name = phase+"_audit.json"
    assign_weights(train)
    counts = Counter(s["label"] for r in train for s in r["entities"])
    assert counts.keys()==original["train"]["labels"].keys()
    assert len(set(map(normalized,train)))==len(train)
    for row in train:
        assert row["split"]=="train" and not normalized_values(row)&blocked
        assert masked(row) not in patterns
        end = 0
        for s in row["entities"]:
            assert end<=s["start"]<s["end"]<=len(row["text"])
            end = s["end"]
    for i in range(0,len(train),512):
        block = train[i:i+512]
        batch = tok([r["text"] for r in block],return_offsets_mapping=True)
        for row,ids,off in zip(block,batch.input_ids,batch.offset_mapping):
            assert not align(row,ids,off,tok.unk_token_id)
    balance = check_balance(train,tok,counts)
    payload = b"".join((json.dumps(r,ensure_ascii=False)+"\n").encode() for r in train)
    changes = dict(stats,added=len(extra),additional_negatives=sum(not r["entities"] for r in extra),
                   new_languages=Counter(r["language"] for r in extra),
                   new_labels=Counter(s["label"] for r in extra for s in r["entities"]),
                   new_patterns=len(set(map(masked,extra))))
    report = dict(changes=changes,validation=original["validation"],
                  original_train_sha256=original["train"]["sha256"],
                  frozen_test_sha256=original.get("frozen_test_sha256") or original["test"]["sha256"],
                  train=dict(rows=len(train),annotations=sum(counts.values()),labels=counts,
                             balance=balance,sha256=hashlib.sha256(payload).hexdigest()))
    files = {"train.jsonl":payload,"validation.jsonl":(DEST/"validation.jsonl").read_bytes()}
    folder.mkdir(exist_ok=True)
    if challenge is not None:
        content = b"".join((json.dumps(r,ensure_ascii=False)+"\n").encode() for r in challenge)
        files["challenge.jsonl"] = content
        (folder/"challenge.jsonl").write_bytes(content)
        report["challenge"] = dict(rows=len(challenge),sha256=hashlib.sha256(content).hexdigest(),
            labels=Counter(s["label"] for r in challenge for s in r["entities"]),
            negatives=sum(not r["entities"] for r in challenge),
            patterns=len(set(map(masked,challenge))))
    audit = (json.dumps(report,indent=2,sort_keys=True)+"\n").encode()
    (folder/"train.jsonl").write_bytes(payload)
    (DATA/"audits"/audit_name).write_bytes(audit)
    files[audit_name] = audit
    # Stable timestamps keep the notebook checksum reproducible.
    from zipfile import ZipInfo
    path = OUT.parent/f"cld_{phase}.zip"
    with ZipFile(path.with_suffix(".tmp"),"w") as z:
        for name,content in files.items():
            z.writestr(ZipInfo(name),content,compress_type=ZIP_DEFLATED)
    path.with_suffix(".tmp").replace(path)
    print(changes,len(train),sum(counts.values()),balance["weighted_ratio"])


if __name__=="__main__":
    build()
