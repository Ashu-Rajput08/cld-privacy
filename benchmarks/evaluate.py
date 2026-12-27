"""Frozen test comparison. Store only aggregate metrics and provenance."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from cld import Finding
from cld.hybrid import combine
from compare import evaluate

DATA = Path("data")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def summarize(rows, predictions):
    report = evaluate(rows,predictions,False)
    report["rows"] = len(rows)
    partial = missed = 0
    for row, found in zip(rows,predictions,strict=True):
        for item in row["entities"]:
            covered = [any(s.start<=i<s.end for s in found)
                       for i in range(item["start"],item["end"]) if not row["text"][i].isspace()]
            missed += int(not any(covered))
            partial += int(any(covered) and not all(covered))
    assert missed+partial==report["exposed"]
    report.update(partial=partial,fully_missed=missed)
    for field in ("language","source"):
        groups = {}
        for key in sorted({r[field] for r in rows}):
            subset = [(r,p) for r,p in zip(rows,predictions) if r[field]==key]
            result = evaluate(*zip(*subset), False)
            result.pop("per_label")
            groups[key] = dict(result,rows=len(subset))
        report[field] = groups
    return report


def compare(rows, model):
    texts = [r["text"] for r in rows]
    predictions = {"model":model, "rules":[combine(t,()) for t in texts],
                   "hybrid":[combine(t,p) for t,p in zip(texts,model,strict=True)]}
    results = {k:summarize(rows,v) for k,v in predictions.items()}
    changes = Counter()
    for row,raw,merged in zip(rows,model,predictions["hybrid"],strict=True):
        g = {Finding(**s) for s in row["entities"]}
        added = set(merged)-set(raw)
        removed = set(raw)-set(merged)
        changes.update(correct_added=len(added&g),correct_lost=len(removed&g),
                       false_added=len(added-g),false_removed=len(removed-g))
    return results,changes


def main(checkpoint):
    import torch
    import transformers
    from cld.minilm import MiniLM
    torch.set_num_threads(4)
    audit = json.loads((DATA/"audits/phase5_audit.json").read_text())["test"]
    freeze = json.loads((DATA/"audits/phase71_audit.json").read_text())
    prev = json.loads((Path("benchmarks/development.json")).read_text())["71"]
    path = DATA/"processed/phase5/test.jsonl"
    if digest(checkpoint)!=prev["checkpoint_sha256"]:
        raise ValueError("This ZIP is not the Phase 7.1 checkpoint used in Phase 8")
    raw = path.read_bytes()
    if not hashlib.sha256(raw).hexdigest()==audit["sha256"]==freeze["frozen_test_sha256"]:
        raise ValueError("Test input changed")
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows)==audit["rows"]==5000 and all(r["split"]=="test" for r in rows)
    assert Counter(s["label"] for r in rows for s in r["entities"])==audit["labels"]
    assert len(audit["labels"])==40
    sources = [Path("src/cld")/f for f in ("hybrid.py","checksums.py","minilm.py","privacy.py")]
    sources += [Path("benchmarks/compare.py"),Path(__file__)]
    frozen = {p.name:digest(p) for p in sources}
    print("Verified checkpoint, test hash, rows and labels",flush=True)
    detector = MiniLM(checkpoint)
    assert {s[2:] for s in detector.names.values() if s.startswith("B-")}==set(audit["labels"])
    predictions = []
    for start in range(0,len(rows),1000):
        predictions.extend(detector.predict([r["text"] for r in rows[start:start+1000]]))
        print(len(predictions),"rows processed",flush=True)
    results,changes = compare(rows,predictions)
    assert frozen=={p.name:digest(p) for p in sources}
    for name,r in results.items():
        print(name,r["micro"],r["macro_f1"],r["flagged"],r["negatives"],r["exposed"])
    print(changes)
    report = dict(checkpoint_sha256=prev["checkpoint_sha256"],test_sha256=audit["sha256"],
                  code_sha256=frozen,torch=str(torch.__version__),transformers=transformers.__version__,
                  device="cpu",systems=results,model_to_hybrid=changes)
    target = Path("benchmarks/results.json")
    target.with_suffix(".tmp").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    target.with_suffix(".tmp").replace(target)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint",type=Path)
    main(parser.parse_args().checkpoint)
