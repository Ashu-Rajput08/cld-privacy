"""Read-only audit of saved CLD rows. Optionally pass a local MiniLM tokenizer directory."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from itertools import combinations
import re

from generate_synthetic import OUT, LANGS, generate_splits, load_phrases


def alignment(rows, tokenizer):
    batch = tokenizer([r["text"] for r in rows], return_offsets_mapping=True)
    counts, flagged = Counter(), []
    for line, (row, ids, offsets) in enumerate(zip(rows, batch.input_ids, batch.offset_mapping), 1):
        counts["max_tokens"] = max(counts["max_tokens"], len(ids))
        counts["over_128"] += len(ids) > 128
        counts["unknown_rows"] += tokenizer.unk_token_id in ids
        for span in row["entities"]:
            a, b = span["start"], span["end"]
            hits = [(x, y) for x, y in offsets if x < b and y > a and x < y]
            if hits and (hits[0][0], hits[-1][1]) == (a, b):
                counts["exact"] += 1
            elif hits and row["text"][hits[0][0]:hits[-1][1]].strip() == row["text"][a:b]:
                counts["whitespace_only"] += 1
            else:
                flagged.append([line, span["label"]])
    return dict(counts=counts, review_lines=flagged)


def audit(rows):
    values = defaultdict(list)
    scripts = Counter()
    negatives = Counter()
    for line, row in enumerate(rows, 1):
        text = row["text"]
        end = 0
        context = ""
        if not row["entities"]:
            negatives[re.sub(r"\d+", "#", text)] += 1
        for span in row["entities"]:
            a, b = span["start"], span["end"]
            if not end <= a < b <= len(text) or text[a:b].strip() != text[a:b]:
                raise ValueError(f"Invalid annotation at line {line}")
            values[span["label"]].append(text[a:b])
            context += text[end:a]
            end = b
        context += text[end:]
        lang = row["language"]
        if (bool(re.search("[अ-ह]", context)) != (lang in ("hi", "mixed")) or
                bool(re.search("[a-zA-Z]", context)) != (lang != "hi")):
            scripts[lang] += 1

    prefixes = {"API_KEY":"demo_", "ACCESS_TOKEN":"sample_", "PAYMENT_CARD":"0000",
                "IFSC":"TEST0", "IBAN":"GB00TEST", "SWIFT_BIC":"TESTIN"}
    return dict(rows=len(rows), unique_texts=len({r["text"] for r in rows}),
                spans=sum(map(len, values.values())), script_errors=scripts,
                languages=Counter(r["language"] for r in rows),
                families=Counter(r["template_family"] for r in rows),
                previous_marker_hits={k:sum(x.startswith(v) for x in values[k]) for k,v in prefixes.items()},
                negative_patterns=len(negatives),
                label_counts={k: dict(total=len(v), distinct=len(set(v))) for k,v in sorted(values.items())})


def fingerprints(rows):
    result = defaultdict(set)
    for row in rows:
        text = row["text"]
        result["texts"].add(text)
        result["components"].update(row["components"])
        for span in reversed(row["entities"]):
            a, b = span["start"], span["end"]
            result["values"].add(text[a:b])
            text = text[:a] + " @ " + text[b:]
        result["masked_patterns"].add(" ".join(re.sub(r"\d+", "#", text.casefold()).split()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer")
    args = parser.parse_args()
    templates = load_phrases()
    report = {"unique_training_phrases": {lang: len({t[lang] for group in templates.values()
              for t in group}) for lang in LANGS}, "overlap": {}}
    if args.tokenizer:
        from transformers import XLMRobertaTokenizerFast
        tokenizer = XLMRobertaTokenizerFast.from_pretrained(args.tokenizer, local_files_only=True)
    signatures = {}
    for split, expected in generate_splits().items():
        data = (OUT / f"synthetic_{split}.jsonl").read_bytes()
        rows = [json.loads(line) for line in data.splitlines()]
        section = report[split] = audit(rows)
        section["identical_to_default"] = rows == expected
        section["sha256"] = hashlib.sha256(data).hexdigest()
        signatures[split] = fingerprints(rows)
        if args.tokenizer:
            section["alignment"] = alignment(rows, tokenizer)
    for a,b in combinations(signatures,2):
        report["overlap"][f"{a}/{b}"] = {
            k:len(v & signatures[b][k]) for k,v in signatures[a].items()}
    print(json.dumps(report, indent=2))
