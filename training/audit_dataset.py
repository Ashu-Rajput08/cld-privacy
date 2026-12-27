"""Independently read final files and check splits, labels, and tokenizer boundaries."""
from collections import Counter, defaultdict
from itertools import combinations
import json
import hashlib
import math
from maskara_languages import context, reviewed
from balance import bio_targets

from transformers import XLMRobertaTokenizerFast
from prepare_dataset import DEST, TOKENIZER
from audit_synthetic import alignment
from generate_synthetic import DATA, LANGS, load_phrases
from synthetic import SPLITS, strings
from sources import QUOTAS, masked, uncovered, normalized_values, suspect_annotation


def check_balance(rows, tokenizer, labels):
    total = sum(labels.values())
    target = total / len(labels)
    mass = Counter()
    n = 0
    for start in range(0, len(rows), 512):
        block = rows[start:start+512]
        batch = tokenizer([r["text"] for r in block], return_offsets_mapping=True)
        for row, offsets in zip(block, batch.offset_mapping):
            tags, weights = bio_targets(row, offsets, 1.0)
            for span in row["entities"]:
                assert math.isclose(span["loss_weight"], target / labels[span["label"]])
            for tag, weight in zip(tags, weights):
                if tag in (None, "O"):
                    assert weight == float(tag == "O")
                else:
                    mass[tag[2:]] += weight
                    n += 1
    assert mass.keys() == labels.keys()
    assert all(math.isclose(x, target) for x in mass.values())
    return dict(entity_scale=n/total, entity_tokens=n,
                raw_ratio=max(labels.values())/min(labels.values()),
                weighted_ratio=round(max(mass.values())/min(mass.values()), 8),
                token_weight_by_label={k:round(v*n/total, 6) for k,v in mass.items()})


def inspect(rows, split, tokenizer):
    labels = set(load_phrases())
    counts = {key: Counter() for key in ("source", "language", "labels", "negative_by_source")}
    keys = defaultdict(set)
    language_labels = defaultdict(set)
    for i, row in enumerate(rows, 1):
        text = row["text"]
        src = row["source"]
        assert text.strip() and row["split"] == split and row["components"], (split, i)
        counts["source"][src] += 1
        counts["language"][row["language"]] += 1
        keys["normalized_texts"].add(" ".join(text.casefold().split()))
        keys["components"].update(row["components"])
        keys["patterns"].add(masked(row))
        keys["values"].update(strings(row))
        keys["normalized_values"].update(normalized_values(row))
        if src == "cld_synthetic":
            keys["synthetic_values"].update(strings(row))
        else:
            keys["documents"].add(row["document"])
            assert not uncovered(row), (split,i)
            assert not suspect_annotation(row), (split,i)
        end = 0
        if not row["entities"]:
            counts["negative_by_source"][src] += 1
        for span in row["entities"]:
            a, b, k = span["start"], span["end"], span["label"]
            assert end <= a < b <= len(text) and text[a:b].strip() == text[a:b], (split,i)
            assert k in labels, (split,i,k)
            assert ("loss_weight" in span) == (split == "train")
            counts["labels"][k] += 1
            if src == "cld_synthetic":
                language_labels[row["language"]].add(k)
            end = b
    assert all(language_labels[lang] == labels for lang in LANGS)
    assert len(keys["normalized_texts"]) == len(rows)
    assert len(keys["documents"]) == len(rows) - counts["source"]["cld_synthetic"]
    quotas = dict(QUOTAS, cld_synthetic=25000)
    assert counts["source"] == {k:v*(8 if split=="train" else 1)//10 for k,v in quotas.items()}
    tokens = Counter()
    for start in range(0,len(rows),512):
        block = alignment(rows[start:start+512], tokenizer)
        assert not block["review_lines"], (split,start,block["review_lines"][:4])
        c = block["counts"]
        tokens["max_tokens"] = max(tokens["max_tokens"], c.pop("max_tokens"))
        tokens.update(c)
    assert not tokens["over_128"] and not tokens["unknown_rows"]
    assert sum(counts["labels"].values()) == tokens["whitespace_only"] + tokens["exact"]
    return dict(rows=len(rows), annotations=sum(counts["labels"].values()),
                tokenizer=tokens, masked_patterns=len(keys["patterns"]), **counts), keys


def main():
    tok = XLMRobertaTokenizerFast.from_pretrained(TOKENIZER, local_files_only=True)
    report = json.loads((DEST/"build.json").read_text(encoding="utf8"))
    keys = {}
    patterns = Counter()
    review = {k:Counter() for k in ("und", "hinglish", "basis")}
    for split in SPLITS:
        data = (DEST/f"{split}.jsonl").read_bytes()
        rows = [json.loads(x) for x in data.splitlines()]
        summary, keys[split] = inspect(rows,split,tok)
        if split == "train":
            summary["balance"] = check_balance(rows, tok, summary["labels"])
        for row in rows:
            if row["source"] == "maskara":
                key = context(row)
                patterns[key] += 1
                entry = reviewed()[key]
                assert row["language"] == entry["language"] in {"en", "hinglish", "zxx"}
                assert row["language_basis"] == entry["basis"]
                review[row["language_before_review"]][row["language"]] += 1
                review["basis"][entry["basis"]] += 1
        summary["sha256"] = hashlib.sha256(data).hexdigest()
        report[split] = summary
        print(split, summary["rows"], summary["annotations"], summary["language"],
              summary["negative_by_source"],summary["tokenizer"], flush=True)
    assert patterns == {k:int(v["rows"]) for k,v in reviewed().items()}
    assert sum(review["und"].values()) == 9625
    assert review["hinglish"] == {"hinglish": 375}
    report["maskara_review"] = dict(patterns=len(patterns), **review)
    print(report["maskara_review"])
    report["overlap"] = {}
    for a,b in combinations(SPLITS,2):
        common = {k:len(v & keys[b][k]) for k,v in keys[a].items()}
        print(a,b,common)
        assert not any(common.values())
        report["overlap"][f"{a}/{b}"] = common
    (DATA/"audits/phase5_audit.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
