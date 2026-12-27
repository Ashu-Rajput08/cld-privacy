"""Compare character-level predictions with the same policy on frozen development data."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from cld import Finding
from cld.hybrid import combine


def scores(correct,predicted,support):
    return dict(precision=correct/max(1,predicted),recall=correct/max(1,support),
                f1=2*correct/max(1,predicted+support),tp=correct,fp=predicted-correct,
                fn=support-correct,support=support)


def evaluate(rows, predictions, hybrid):
    gold,pred,tp = Counter(),Counter(),Counter()
    negatives = flagged = exposed = 0
    for row,items in zip(rows,predictions,strict=True):
        text = row["text"]
        if hybrid:
            items = combine(text,items)
        g = {Finding(**s) for s in row["entities"]}
        p = set(items)
        gold.update(i.label for i in g)
        pred.update(i.label for i in p)
        tp.update(i.label for i in g&p)
        negatives += int(not g)
        flagged += int(not g and bool(p))
        # Count an entity as exposed if any non-space character would remain.
        for s in g:
            exposed += any(not text[i].isspace() and not any(t.start<=i<t.end for t in p)
                           for i in range(s.start,s.end))
    labels = {k:scores(tp[k],pred[k],gold[k]) for k in sorted(gold.keys()|pred.keys())}
    return dict(micro=scores(sum(tp.values()),sum(pred.values()),sum(gold.values())),
                macro_f1=sum(labels[k]["f1"] for k in gold)/len(gold),
                negatives=negatives,flagged=flagged,exposed=exposed,per_label=labels)


def compare(paths,cache=False):
    import torch
    from cld.minilm import MiniLM
    torch.set_num_threads(4)
    audit = json.loads(Path("data/audits/phase71_audit.json").read_text())
    report = {}
    for version,path in zip(("7","71"),paths,strict=True):
        with path.open("rb") as f:
            digest = hashlib.file_digest(f,"sha256").hexdigest()
        model = None
        results = report[version] = dict(checkpoint_sha256=digest)
        for name,folder in [("challenge","phase71"),("validation","phase5")]:
            raw = Path(f"data/processed/{folder}/{name}.jsonl").read_bytes()
            checksum = hashlib.sha256(raw).hexdigest()
            assert checksum==audit[name]["sha256"]
            rows = [json.loads(line) for line in raw.splitlines()]
            cache_path = Path(f".cache/p8-{version}-{name}.json")
            hit = json.loads(cache_path.read_text()) if cache and cache_path.exists() else {}
            if hit.get("model")==digest and hit.get("data")==checksum:
                predictions = [[Finding(**i) for i in r] for r in hit["preds"]]
            else:
                model = model or MiniLM(path)
                predictions = model.predict([r["text"] for r in rows])
                if cache:
                    cache_path.parent.mkdir(exist_ok=True)
                    cache_path.write_text(json.dumps(dict(model=digest,data=checksum,
                        preds=[[asdict(s) for s in items] for items in predictions])))
            result = results[name] = dict(sha256=checksum,rows=len(rows))
            for mode in ("model","hybrid"):
                s = result[mode] = evaluate(rows,predictions,mode=="hybrid")
                print(version,name,mode,s["micro"],round(s["macro_f1"],5),s["flagged"],s["exposed"],flush=True)
    Path("benchmarks/development.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase7",type=Path)
    parser.add_argument("phase71",type=Path)
    parser.add_argument("--cache",action="store_true",help="Reuse model spans when changing rules only")
    args = parser.parse_args()
    compare([args.phase7,args.phase71],args.cache)
