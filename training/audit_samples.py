"""Offline sample audit. Counts candidate labels, not approved training records."""
import ast
from collections import Counter
import csv
import hashlib
import json
import re

from sample_data import RAW, SOURCES

FIELDS = {
    "maskara": ("text", "entities"),
    "nemotron": ("text", "spans"),
    "gretel": ("generated_text", "pii_spans"),
    "openpii": ("source_text", "privacy_mask"),
}


def audit(name, mapping):
    folder = RAW / name
    meta = json.loads((folder / "source.json").read_text())
    assert meta["rows_revision"] == meta["card_revision"]
    raw = (folder / "sample.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.decode().split("\n") if line]
    text_key, span_key = FIELDS[name]
    seen, counts, labels, languages = set(), Counter(), Counter(), Counter()
    for row in rows:
        text, spans = row[text_key], row[span_key]
        if isinstance(spans, str):
            spans = ast.literal_eval(spans)
        languages[row.get("language", row.get("locale"))] += 1
        counts["devanagari_rows"] += bool(re.search(r"[\u0900-\u097f]", text))
        counts["duplicate_rows"] += text in seen
        seen.add(text)
        counts["empty_annotations"] += not spans
        end = 0
        for span in sorted(spans, key=lambda s: s["start"]):
            start, stop = span["start"], span["end"]
            labels[span["label"]] += 1
            counts["invalid_bounds"] += not (0 <= start < stop <= len(text))
            counts["overlap"] += start < end
            end = max(end, stop)
            value = text[start:stop]
            counts["outer_whitespace"] += value != value.strip()
            expected = span.get("text", span.get("value"))
            if expected is not None:
                counts["value_checks"] += 1
                counts["non_string_values"] += not isinstance(expected, str)
                counts["value_mismatch"] += str(expected) != value
    return dict(**meta, sha256=hashlib.sha256(raw).hexdigest(), rows=len(rows),
                spans=sum(labels.values()), languages=languages, checks=counts,
                candidate_counts={k: sum(labels[x] for x in v[name].split("|"))
                                  for k, v in mapping.items() if v[name]},
                source_counts=labels,
                unmapped=sorted(set(labels) - {x for v in mapping.values() for x in v[name].split("|")}))


def main():
    with (RAW.parent / "label_map.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    mapping = {r["cld"]: r for r in rows}
    assert len(mapping) == len(rows) == 40
    for name in SOURCES:
        labels = [x for r in rows for x in r[name].split("|") if x]
        assert len(labels) == len(set(labels))
    results = {name: audit(name, mapping) for name in SOURCES}
    totals = {k: sum(v["candidate_counts"].get(k, 0) for v in results.values()) for k in mapping}
    report = dict(sources=results, candidate_counts=totals,
                  gaps=[k for k, count in totals.items() if not count])
    (RAW.parent/"audits/audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    for name, result in results.items():
        print(name, result["rows"], result["spans"], result["languages"], result["checks"])
    print(totals)


if __name__ == "__main__":
    main()
