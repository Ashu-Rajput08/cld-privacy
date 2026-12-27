"""Build local Phase 5 JSONL files. Run after fetch_sources.py."""
from collections import Counter
import json
import random

from transformers import XLMRobertaTokenizerFast

from fetch_sources import REVS
from generate_synthetic import DATA, OUT
from sources import QUOTAS, align, external, masked, normalized_values
from synthetic import synthetic
from maskara_languages import reviewed, context
from balance import assign_weights

DEST = OUT / "phase5"
TOKENIZER = DATA.parent / ".cache/minilm"


def export_synthetic():
    # A view of the three files, never an extra training source.
    path = OUT / "synthetic.jsonl"
    with path.with_suffix(".tmp").open("wb") as output:
        for split in ("train", "validation", "test"):
            with (DEST / f"{split}.jsonl").open("rb") as source:
                for line in source:
                    if json.loads(line)["source"] == "cld_synthetic":
                        output.write(line)
    path.with_suffix(".tmp").replace(path)


def check_synthetic(splits, tokenizer):
    texts, patterns = set(), {}
    for split, rows in splits.items():
        for start in range(0, len(rows), 512):
            block = rows[start:start+512]
            batch = tokenizer([r["text"] for r in block], return_offsets_mapping=True)
            for rec, ids, offsets in zip(block, batch.input_ids, batch.offset_mapping):
                reason = align(rec, ids, offsets, tokenizer.unk_token_id)
                if reason:
                    raise ValueError((reason, rec["components"], rec["text"]))
                text = " ".join(rec["text"].casefold().split())
                sig = masked(rec)
                if patterns.get(sig, split) != split or text in texts:
                    raise ValueError(("duplicate",rec["components"]))
                patterns[sig] = split
                texts.add(text)
    return texts, patterns


def build():
    tokenizer = XLMRobertaTokenizerFast.from_pretrained(TOKENIZER, local_files_only=True)
    splits = synthetic()
    texts, patterns = check_synthetic(splits, tokenizer)
    report = dict(revisions=REVS, cleaning={})
    owners = {val:split for split,rows in splits.items() for row in rows for val in normalized_values(row)}
    for name in QUOTAS:
        rows, stats = external(name, tokenizer, texts, patterns, owners)
        report["cleaning"][name] = stats
        for row in rows:
            if name == "maskara":
                entry = reviewed()[context(row)]
                row["language_before_review"] = row["language"]
                row["language"] = entry["language"]
                row["language_basis"] = entry["basis"]
            splits[row["split"]].append(row)
    assign_weights(splits["train"])
    DEST.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        random.Random("cld-phase5-" + split).shuffle(rows)
        print(split, Counter(r["source"] for r in rows))
        path = DEST / f"{split}.jsonl"
        with path.with_suffix(".tmp").open("w",encoding="utf8",newline="\n") as f:
            for row in rows:
                record = {key:row[key] for key in ("text","entities","source","language","split","components")}
                for key in ("template_family","document","source_row","char_start",
                            "language_before_review","language_basis"):
                    if key in row:
                        record[key] = row[key]
                f.write(json.dumps(record, ensure_ascii=False)+"\n")
        path.with_suffix(".tmp").replace(path)
    (DEST/"build.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    export_synthetic()


if __name__ == "__main__":
    build()
