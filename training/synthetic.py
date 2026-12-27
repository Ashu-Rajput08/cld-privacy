"""Grow the pilot with split-specific templates and disjoint synthetic values."""
from collections import Counter
import csv
import random
from generate_synthetic import DATA, LANGS, HOLDOUT_NEGATIVES, generate, generate_splits, values

SPLITS = ("train", "validation", "test")


def strings(row):
    return {row["text"][s["start"]:s["end"]] for s in row["entities"]}


def expand_holdout(split, seed_rows, excluded):
    rng = random.Random("phase5-" + split)
    rows = list(seed_rows)
    seen = {x["text"] for x in rows}
    with (DATA / "templates/synthetic_validation_fields.csv").open(encoding="utf8") as f:
        fields = list(csv.DictReader(f, delimiter="|"))
    with (DATA / "templates/synthetic_test_phrases.csv").open(encoding="utf8") as f:
        pairs = list(csv.DictReader(f, delimiter="|"))
    # Give every label the same number of positive scenarios per language.
    for col, lang in enumerate(LANGS):
        form = split == "validation"
        for j, item in enumerate(fields if form else pairs):
            keys = [item["label"]] if form else item["labels"].split()
            field = item["en" if lang == "mixed" else lang] if form else None
            for rep in range(2, 14 if form else 28):
                for _ in range(200):
                    sample = values(rng, lang)
                    if any(sample[k] in excluded for k in keys):
                        continue
                    if form:
                        title = ("Revision", "संशोधन", "Badlav", "संशोधन")[col]
                        phrase = f"{title} {rng.randrange(10,100)} / {field} : @"
                    else:
                        intro = rng.choice([("", "", "", ""),
                            ("From my notes\n","मेरी डायरी से\n","Mere notes se\n","मेरे notes से\n"),
                            ("Question for the team\n","दल से सवाल\n","Team se sawaal\n","Team से सवाल\n")])
                        phrase = intro[col] + item[lang]
                    chunks = phrase.split("@")
                    text, spans = chunks[0], []
                    for label, tail in zip(keys, chunks[1:]):
                        val = sample[label]
                        spans.append(dict(start=len(text), end=len(text)+len(val), label=label))
                        text += val + tail
                    if text not in seen:
                        break
                else:
                    raise ValueError((split, lang, keys))
                seen.add(text)
                rows.append(dict(text=text, entities=spans, language=lang, source="cld_synthetic",
                                 split=split, components=[f"{split}-{j}"],
                                 template_family="form" if form else "dialogue"))
        for j in range(57):
            prompt = HOLDOUT_NEGATIVES[split][j % 2][col]
            text = f"{prompt} {rng.randrange(10000, 99999)}"
            while text in seen:
                text = f"{prompt} {rng.randrange(10000, 99999)}"
            seen.add(text)
            rows.append(dict(text=text, entities=[], language=lang, source="cld_synthetic",
                             components=[f"{split}-negative-{j % 2}"], split=split, template_family="negative"))
    assert len(rows) == len(seen) == 2500
    return rows


def synthetic():
    pilot = generate_splits()
    # Reserve both pilot holdouts first, especially important for short codes.
    reserved = {s: set().union(*(strings(x) for x in pilot[s])) for s in SPLITS}
    available = sorted({f"{m:02}/{y}" for m in range(1, 13) for y in range(27, 40)}
                       - set.union(*reserved.values()))
    validation = expand_holdout("validation", pilot["validation"],
                                reserved["train"] | reserved["test"] | set(available[::2]))
    val_values = set().union(*(strings(x) for x in validation))
    # Expiry dates have a tiny vocabulary. Reserve the original test values.
    test = expand_holdout("test", pilot["test"], reserved["train"] | val_values)
    excluded = val_values | set().union(*(strings(x) for x in test))
    train = pilot["train"]
    seen = {x["text"] for x in train}
    counts = Counter((x["language"], x["primary"]) for x in train)
    # Per language: 40 classes x 110 positives and 600 true negatives.
    for seed in range(43, 60):
        for row in generate(seed):
            key = row["language"], row["primary"]
            if counts[key] >= (110 if key[1] else 600):
                continue
            if row["text"] in seen or strings(row) & excluded:
                continue
            train.append(row)
            seen.add(row["text"])
            counts[key] += 1
        if len(train) == 20000:
            break
    if len(train) != 20000:
        raise ValueError(counts)
    return dict(train=train, validation=validation, test=test)
