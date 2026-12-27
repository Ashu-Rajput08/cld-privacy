"""Normalize external training annotations to CLD's half-open character spans."""
import ast
from collections import Counter
import csv
import hashlib
import json
import random
import re
import unicodedata

from generate_synthetic import DATA
from sample_data import RAW
from synthetic import SPLITS, strings

QUOTAS = dict(maskara=10000, nemotron=7000, gretel=5000, openpii=3000)
FIELDS = dict(maskara=("text", "entities"), nemotron=("text", "spans"),
              gretel=("generated_text", "pii_spans"), openpii=("source_text", "privacy_mask"))


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def aliases(name):
    with (DATA / "label_map.csv").open(encoding="utf8") as f:
        return {alias: row["cld"] for row in csv.DictReader(f)
                for alias in row[name].split("|") if alias}


def source_rows(name):
    folder = RAW / name / "phase5"
    if name == "openpii":
        for page in sorted(folder.glob("*.jsonl")):
            with page.open(encoding="utf8") as f:
                for i, line in enumerate(f, int(page.stem)):
                    yield i, json.loads(line)
        return
    import pyarrow.parquet as pq
    file = pq.ParquetFile(next(folder.glob("*.parquet")))
    index = 0
    for batch in file.iter_batches(batch_size=1024):
        for row in batch.to_pylist():
            yield index, row
            index += 1


def normalized_values(row):
    return {" ".join(unicodedata.normalize("NFKC", v).casefold().split()) for v in strings(row)}


def suspect_annotation(row):
    for span in row["entities"]:
        v = row["text"][span["start"]:span["end"]]
        label = span["label"]
        if row["source"] == "maskara" and ('"' in v or v.count("(") != v.count(")")):
            return True
        if label == "ADDRESS" and not any(ch.isalpha() for ch in v):
            return True
        if label == "PAYMENT_CARD" and not re.fullmatch(r"[0-9xX*]{12,19}", re.sub(r"[ -]", "", v)):
            return True
        if label == "PIN" and not re.fullmatch(r"[0-9]{4,6}", v):
            return True
    return False


def masked(row):
    text = row["text"]
    for s in reversed(row["entities"]):
        text = text[:s["start"]] + " @ " + text[s["end"]:]
    return " ".join(re.sub(r"\d+", "#", text.casefold()).split())


# Discard suspicious excerpts instead of inventing labels for unannotated text.
UNCOVERED = re.compile(
    r"\b[\w.+-]+@[\w.-]+\.\w+|"
    r"\b(?:dob|birth date|date of birth|born on|expir\w*|valid thru|date of expiry)"
    r"\b[^@\d\n]{0,22}\d|"
    r"\b(?:otp|pin|cvv|cvc|card number|account no\.?|account number|employee id|"
    r"passport no\.?|phone|mobile|tel|fax|student id|aadhaar|uan|pran)\s*[:=]\s*[+(]?\d|"
    r"\b(?:password|access_token|api_key|iban|upi id)\s*[:=]\s*[\w-]+|"
    r"\b\d{4}[- ]\d{4}[- ]\d{4}[- ]\d{4}\b", re.I)


def uncovered(row):
    text = row["text"]
    for s in reversed(row["entities"]):
        text = text[:s["start"]] + " @ " + text[s["end"]:]
    return bool(UNCOVERED.search(text))


def clean(name, row, mapping):
    t, field = FIELDS[name]
    text, spans = row[t], row[field]
    if name in ("openpii", "gretel") and row["language"] not in ("en", "English"):
        raise ValueError("language")
    if name == "maskara" and row["template_family"] in ("sms_otp", "account_number"):
        raise ValueError("ambiguous_negative")
    if isinstance(spans, str):
        try:
            spans = json.loads(spans)
        except json.JSONDecodeError:
            spans = ast.literal_eval(spans)
    result = []
    for s in sorted(spans, key=lambda x:x["start"]):
        raw = s["label"]
        label = mapping.get(raw)
        if not label:
            continue
        a, b = s["start"], s["end"]
        if not 0 <= a < b <= len(text):
            raise ValueError("offset")
        v = text[a:b]
        if str(s.get("text", s.get("value", v))) != v:
            raise ValueError("mismatch")
        a += len(v) - len(v.lstrip())
        b -= len(v) - len(v.rstrip())
        if text[a:b].startswith("[") and text[a:b].endswith("]"):
            a, b = a+1, b-1
        if name == "maskara":
            prefix = re.match(r"(?i)(?:(?:aadhaar|pan|dl|dob|uidai|ind|passport|aadhar|uid|phone|license)"
                              r"(?:\s+(?:no\.?|number|card))?\s*[:#-]\s*)+", text[a:b])
            if prefix:
                a += prefix.end()
            if label == "PERSON":
                title = re.match(r"(?i)(?:mr|mrs|ms|dr|prof)\.?\s+", text[a:b])
                if title:
                    a += title.end()
            if label == "AADHAAR":
                a += re.match(r"(?i)(?:aadhaar no\.\s*)?", text[a:b]).end()
                if len(re.sub(r"\D", "", text[a:b])) != 12 or re.search("[a-zA-Z]", text[a:b]):
                    raise ValueError("id_boundary")
        if a >= b or (result and a < result[-1]["end"]):
            raise ValueError("empty_or_overlap")
        v = text[a:b]
        if v != v.strip() or (label == "PERSON" and (len(v)>45 or re.search(r"[\d:=@]",v) or
                re.search(r"(?i)\b(?:bhai|customer|name|unknown|redacted|placeholder|company|bank|"
                          r"street|corporation|llc|ltd|inc|limited|avenue|road|fund|group|financial|"
                          r"corp|trust|capital|international|services|finance|investments)\b",v))):
            raise ValueError("suspect_span")
        if label in ("EMAIL","UPI_ID") and not re.fullmatch(r"[^\s@]+@[^\s@]+",v):
            raise ValueError("suspect_span")
        if label == "PHONE" and sum(x.isdigit() for x in v) < 7:
            raise ValueError("suspect_span")
        if label == "ADDRESS":
            postal = re.search(r"(?:,\s*|\s+-?\s*)(?:PIN\s*)?(\d{6})$", text[a:b])
            if postal and postal.start() > 0:
                result.extend([dict(start=a,end=a+postal.start(),label=label),
                               dict(start=b-6,end=b,label="POSTAL_CODE")])
                continue
        if result and label in ("PERSON", "ADDRESS") and result[-1]["label"] == label:
            gap = text[result[-1]["end"]:a]
            if gap in (" ", "-", ""):
                result[-1]["end"] = b
                continue
        result.append(dict(start=a,end=b,label=label))
    if not result:
        raise ValueError("no_target")
    return text, result


def excerpt(text, spans, idx):
    # One contiguous window per source document. No partially annotated entities.
    if len(text) <= 300:
        return text, spans, 0
    center = spans[idx % len(spans)]["start"]
    start = max(0, min(center - 100, len(text)-300))
    end = min(len(text), start+300)
    if start:
        start = text.find(" ",start,center)+1 or start
    if end < len(text):
        boundary = text.rfind(" ",center,end)
        if boundary > center:
            end = boundary
    for s in spans:
        if s["start"] < start < s["end"]:
            start = s["start"]
        if s["start"] < end < s["end"]:
            end = s["end"]
    sub = [dict(label=s["label"],start=s["start"]-start,end=s["end"]-start)
           for s in spans if start <= s["start"] < end]
    return text[start:end], sub, start


def align(row, ids, offsets, unk):
    if len(ids) > 128:
        return "long"
    if unk in ids:
        return "unknown"
    for s in row["entities"]:
        a,b = s["start"],s["end"]
        hits = [(x,y) for x,y in offsets if x < b and y > a and x < y]
        if not hits or row["text"][hits[0][0]:hits[-1][1]].strip() != row["text"][a:b]:
            return "boundary"
    return None


def external(name, tokenizer, texts, patterns, owners):
    from itertools import islice
    mapping = aliases(name)
    rng = random.Random(name)
    target = QUOTAS[name]
    left = dict(zip(SPLITS, (target*8//10, target//10, target//10)))
    stats = Counter()
    stream = source_rows(name)
    picked = []
    docs = set()
    for batch in iter(lambda: list(islice(stream, 512)), []):
        candidates = []
        for idx, raw in batch:
            stats["examined"] += 1
            try:
                text, spans = clean(name,raw,mapping)
            except (ValueError,SyntaxError) as exc:
                stats[str(exc)[:40]] += 1
                continue
            doc = digest(" ".join(text.casefold().split()))
            part, entities, start = excerpt(text, spans, idx)
            if not entities or len(part.strip()) < 8:
                stats["short"] += 1
                continue
            family = raw.get("template_family") or raw.get("document_type")
            lang = "en"
            if name == "maskara":
                lang = "hinglish" if "hinglish" in family else "und"
            rec = dict(text=part, entities=entities, source=name, language=lang,
                       source_row=idx, document=doc, char_start=start)
            sig = masked(rec)
            if uncovered(rec):
                stats["possible_unlabeled"] += 1
                continue
            if len(sig.replace("@","").strip()) < 3 or not entities:
                stats["no_context"] += 1
                continue
            group = digest(name + ":" + (family or sig))
            rec["components"] = [name + "-" + group[:20]]
            bucket = int(group[:8],16) % 100
            split = "train" if bucket < 74 else ("validation" if bucket < 87 else "test")
            if left[split] == 0:
                stats["quota"] += 1
                continue
            rec["split"] = split
            candidates.append(rec)
        rng.shuffle(candidates)
        if not candidates:
            continue
        tokens = tokenizer([x["text"] for x in candidates], return_offsets_mapping=True, verbose=False)
        for rec, ids, offsets in zip(candidates, tokens.input_ids, tokens.offset_mapping):
            split = rec["split"]
            text = " ".join(rec["text"].casefold().split())
            sig = masked(rec)
            reason = align(rec, ids, offsets, tokenizer.unk_token_id)
            if not left[split]:
                reason = "quota"
            elif text in texts or rec["document"] in docs:
                reason = "duplicate"
            elif patterns.get(sig, split) != split:
                reason = "pattern_overlap"
            elif suspect_annotation(rec):
                reason = "annotation_review"
            elif any(owners.get(v, split) != split for v in normalized_values(rec)):
                reason = "value_overlap"
            if reason:
                stats[reason] += 1
                continue
            patterns[sig] = split
            for value in normalized_values(rec):
                owners[value] = split
            texts.add(text)
            docs.add(rec["document"])
            left[split] -= 1
            picked.append(rec)
        if not any(left.values()):
            break
    print(name,len(picked),left,stats,flush=True)
    if any(left.values()):
        raise ValueError(f"{name} shortfall {left}")
    return picked, stats
