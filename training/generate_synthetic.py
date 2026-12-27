"""Generate deterministic, fictional CLD training candidates using only Python."""
import argparse
import base64
from collections import Counter
import csv
from datetime import date, timedelta
import json
from pathlib import Path
import random
import string

DATA = Path(__file__).resolve().parents[1] / "data"
LANGS = ("en", "hi", "hinglish", "mixed")
OUT = DATA / "processed"
LOG_KEYS = {
    "API_KEY": "api_key", "PASSWORD": "db_password", "JWT": "session_jwt",
    "PRIVATE_KEY": "private_key", "ACCESS_TOKEN": "access_token",
    "IP_ADDRESS": "remote_ip", "MAC_ADDRESS": "mac_address",
}
# Related fields for multi-entity examples, never held-out evaluation templates.
GROUPS = (
    "PERSON DOB STUDENT_ID EMAIL", "ADDRESS POSTAL_CODE RATION_CARD VOTER_ID",
    "PHONE OTP USERNAME PASSWORD", "PAYMENT_CARD CARD_EXPIRY CVV PIN",
    "BANK_ACCOUNT IFSC UPI_ID PAN", "IBAN SWIFT_BIC", "API_KEY PRIVATE_KEY",
    "ACCESS_TOKEN JWT", "IP_ADDRESS MAC_ADDRESS", "PASSPORT NATIONAL_ID",
    "DRIVING_LICENSE VEHICLE_REG", "MEDICAL_RECORD_ID ABHA",
    "EMPLOYEE_ID UAN PRAN AADHAAR", "GSTIN TAN",
)
PEERS = {k: group.split() for group in GROUPS for k in group.split()}
PREFIX = {
    "en": ("", "Please check this. ", "Support ticket\n", "Correction requested: "),
    "hi": ("", "कृपया जाँचें। ", "सहायता अनुरोध\n", "सुधार चाहिए। "),
    "hinglish": ("", "Zara check karna. ", "Help chahiye\n", "Isko update kar do. "),
    "mixed": ("", "Please जाँचें। ", "Support चाहिए\n", "इसे update करें। "),
}
NEGATIVES = (
    ("Order number #", "ऑर्डर संख्या #", "Order ka number # hai", "ऑर्डर का number # है"),
    ("Ticket # closed", "शिकायत # बंद हुई", "Ticket # band ho gaya", "Ticket # बंद हुआ"),
    ("Invoice total ₹#", "बिल का कुल योग ₹#", "Bill ka total ₹# hai", "बिल का total ₹# है"),
    ("Meeting on %", "बैठक % को है", "Meeting % ko hai", "Meeting % को है"),
    ("Batch # passed", "खेप # स्वीकृत हुई", "Batch # pass hua", "Batch # पास हुआ"),
    ("Subscription ends in ~", "सदस्यता ~ तक है", "Plan ~ tak valid hai", "Plan ~ तक है"),
    ("The OTP never arrived for order #", "ऑर्डर # का ओटीपी नहीं आया", "Order # ka OTP nahi aaya", "ऑर्डर # का OTP नहीं आया"),
    ("Shipment # is overdue", "खेप # देर से पहुँच रही है", "Parcel # abhi tak nahi aaya", "Shipment # अब भी रास्ते में है"),
    ("Version 2.7.4 fixed bug #", "संस्करण 2.7.4 में त्रुटि # ठीक हुई", "Version 2.7.4 mein bug # theek hua", "Version 2.7.4 में गलती # सुधरी"),
    ("Build # failed with HTTP 403", "निर्माण क्रमांक # की त्रुटि 403 है", "Build # pe error 403 aaya", "Build # में त्रुटि 403 आई"),
    ("The product warranty ends in ~", "उत्पाद की गारंटी ~ तक है", "Warranty ~ tak hai", "उत्पाद की warranty ~ तक है"),
    ("Your exam is on %", "परीक्षा की तारीख % है", "Exam % ko hoga", "Exam की तारीख % है"),
    ("Track parcel # without a PIN", "पिन के बिना पार्सल # खोजें", "Parcel # ko bina PIN ke track karo", "PIN के बिना पार्सल # खोजें"),
    ("Model X-# is out of stock", "मॉडल एक्स-# उपलब्ध नहीं है", "Model X-# khatam ho gaya", "Model X-# उपलब्ध नहीं है"),
    ("The flight departs on %", "उड़ान % को है", "Flight % ko hai", "Flight % को है"),
    ("Use invoice # to request a refund", "वापसी के लिए बिल # दें", "Refund ke liye bill # lagao", "Refund के लिए बिल # दें"),
    ("Reset the password after release #", "संस्करण # के बाद पासवर्ड बदलें", "Release # ke baad password badlo", "Release # के बाद पासवर्ड बदलें"),
    ("The campaign reached # people", "अभियान # लोगों तक पहुँचा", "Campaign se # log jude", "Campaign में # लोग जुड़े"),
    ("The GST return was due on %", "जीएसटी विवरणी की अंतिम तिथि % थी", "GST return ki deadline % thi", "GST विवरणी की समय सीमा % थी"),
    ("Demo keycaps cost ₹#", "कीबोर्ड के बटन ₹# के हैं", "Keyboard ke buttons ₹# ke hain", "Keyboard के बटन ₹# के हैं"),
)


def values(r, lang):
    def digits(n):
        return "".join(r.choices(string.digits, k=n))

    def letters(n):
        return "".join(r.choices(string.ascii_uppercase, k=n))

    def grouped(parts):
        return r.choice(["", " ", "-"]).join(parts)

    hi = lang == "hi" or (lang == "mixed" and r.random() < .5)
    first = r.choice(("मीरा", "नमन", "तन्वी", "विवेक", "अनया", "नील", "रीमा", "अमन") if hi
                     else ("Mira", "Naman", "Tanvi", "Vivek", "Anaya", "Neil", "Reema", "Aman"))
    last = r.choice(("राव", "दास", "बोस", "शर्मा", "शाह", "मेहता", "जोशी", "सेन") if hi
                    else ("Rao", "Das", "Bose", "Sharma", "Shah", "Mehta", "Joshi", "Sen"))
    if r.random() < .6:
        first = r.choice(("सिया","रवि","दीपा","इरा","तारा","समीर","प्रिया","उदय","अनिल","विशाल","जया","सीमा","करण","आशा","देव","पूजा") if hi
                         else ("Siya","Ravi","Deepa","Ira","Tara","Sameer","Priya","Uday","Anil","Vishal","Jaya","Seema","Karan","Asha","Dev","Pooja"))
    if r.random() < .6:
        last = r.choice(("नायर","सिंह","मिश्रा","वर्मा","खान","पाटिल","कौर","अली","गुप्ता","कुमार","रेड्डी","पाल") if hi
                        else ("Nair","Singh","Mishra","Verma","Khan","Patil","Kaur","Ali","Gupta","Kumar","Reddy","Pal"))
    street = r.choice(("कल्पना मार्ग", "नमूना गली", "नील पथ") if hi
                      else ("Kalpana Road", "Namuna Lane", "Neel Path"))
    city = r.choice(("जयपुर", "पुणे", "इंदौर") if hi else ("Jaipur", "Pune", "Indore"))
    handle = r.choice(("river", "paper", "moon", "kite", "blue", "mango", "sky", "chai",
                       "dawn", "sand", "leaf", "cobalt")) + r.choice(["", "_", "."]) + digits(r.randint(2, 6))
    expiry = f"{r.randint(1,12):02}/{r.randint(27,39)}"
    dob = (date(1960, 1, 1) + timedelta(days=r.randrange(16400))).strftime(
        r.choice(("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y")))
    region = r.choice(("MH", "RJ", "KA", "DL"))
    pan = letters(3) + "P" + letters(1) + digits(4) + letters(1)
    # Arbitrary format examples, no live issuer, signing keys or token generation.
    def opaque():
        return "".join(r.choices(string.ascii_letters + string.digits, k=r.choice([16,24,32,40])))

    def encoded(obj):
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")

    payload = encoded({"sub": digits(5)})
    header = encoded({"typ": "JWT"})
    # Deliberately fail Luhn. These are training fixtures, never payment credentials.
    card = r.choice("34569") + digits(15)
    if sum(sum(map(int, str(int(c) * (2 if i % 2 == 0 else 1)))) for i, c in enumerate(card)) % 10 == 0:
        card = card[:-1] + str((int(card[-1]) + 1) % 10)
    country, length = r.choice([("GB", 18), ("DE", 18), ("FR", 23), ("NL", 14)])
    iban = country + "00" + (letters(4) + digits(length-4) if country in ("GB","NL") else digits(length))
    return {
        "PERSON": first + " " + last,
        "EMAIL": handle + r.choice(("@example.org", "@example.com", "+test@example.net")),
        "PHONE": r.choice(["+1 202 555 01" + digits(2), "+44 7700 900" + digits(3),
                           r.choice(("+91 ", "")) + grouped([r.choice("6789") + digits(4), "XX" + digits(3)])]),
        "ADDRESS": f"{r.randint(1,999)}/{digits(2)}, {street}, {city}",
        "DOB": dob, "POSTAL_CODE": str(r.randint(1,8)) + digits(5), "USERNAME": handle,
        "PAYMENT_CARD": grouped([card[i:i+4] for i in range(0, 16, 4)]),
        "BANK_ACCOUNT": digits(r.choice([9, 11, 12, 14, 16])),
        "IBAN": iban, "SWIFT_BIC": letters(4) + country + letters(1) + "0" + r.choice(["",digits(3)]),
        "CVV": digits(3), "PIN": digits(r.choice([4, 6])), "CARD_EXPIRY": expiry,
        "PASSWORD": r.choice([opaque(), handle + "!" + letters(3), letters(4) + "-" + handle]),
        "API_KEY": r.choice(["", "demo_", "test-", "sandbox_"]) + opaque(),
        "ACCESS_TOKEN": r.choice(["", "sample_", "mock.", "t-"]) + opaque(),
        "JWT": header + "." + payload + "." + opaque()[:12],
        "PRIVATE_KEY": "-----BEGIN PRIVATE KEY-----\n" + opaque() + "\n-----END PRIVATE KEY-----",
        "IP_ADDRESS": r.choice(("192.0.2.", "198.51.100.", "203.0.113.")) + str(r.randint(1,254)),
        "MAC_ADDRESS": "02:" + ":".join(f"{r.randrange(256):02x}" for _ in range(5)),
        "OTP": digits(r.choice([4, 6])), "PASSPORT": letters(1) + digits(7),
        "DRIVING_LICENSE": region + digits(2) + str(r.randint(2001,2024)) + digits(7),
        "NATIONAL_ID": "000-" + digits(2) + "-" + digits(4),
        "MEDICAL_RECORD_ID": "MR-" + digits(7), "EMPLOYEE_ID": "E" + digits(6),
        "STUDENT_ID": r.choice([digits(6), "BSC/" + digits(5), "24CS" + digits(4)]),
        "VEHICLE_REG": region + digits(2) + letters(2) + digits(4),
        "AADHAAR": grouped([r.choice("01") + digits(3), digits(4), digits(4)]), "PAN": pan,
        "VOTER_ID": letters(3) + digits(7), "UPI_ID": handle + "@" + letters(r.randint(3,9)).lower(),
        "IFSC": letters(4) + "0" + r.choice([digits(6),letters(2)+digits(4)]),
        "GSTIN": r.choice(["00","88","89","98"]) + pan + "1Z" + digits(1),
        "ABHA": grouped([digits(2), digits(4), digits(4), digits(4)]),
        "UAN": digits(12), "PRAN": digits(12),
        "RATION_CARD": r.choice([region + digits(10), digits(12), digits(10)]),
        "TAN": letters(4) + digits(5) + letters(1),
    }


def load_phrases():
    phrases = {}
    with (DATA / "templates/synthetic_phrases.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f, delimiter="|"):
            label = row["label"]
            variants = phrases.setdefault(label, [])
            for lang in LANGS:
                phrase = row[lang]
                if phrase.count("@") != 1 or any(v[lang] == phrase for v in variants):
                    raise ValueError(f"Invalid or repeated {lang} phrase for {label}: {phrase}")
            variants.append(row)
    if any(len(v) != 20 for v in phrases.values()):
        raise ValueError("Expected 20 templates per category")
    return phrases


def generate(seed=42):
    r = random.Random(seed)
    phrases = load_phrases()
    with (DATA / "label_map.csv").open(encoding="utf8") as f:
        labels = [row["cld"] for row in csv.DictReader(f)]
    assert set(labels) == set(phrases) == set(values(r, "en")) == set(PEERS)
    rows, seen = [], set()

    def add(text, spans, family, primary=None, template_id=None, components=()):
        if text in seen:
            return False
        seen.add(text)
        rows.append(dict(text=text, entities=spans, language=lang, source="cld_synthetic",
                         template_family=family, primary=primary, template_id=template_id,
                         components=list(components), split="train"))
        return True

    for column, lang in enumerate(LANGS):
        for label in labels:
            variants = phrases[label]
            for i in range(len(variants) * 2):
                index = i % len(variants)
                template_id = f"{label}-{index + 1:02}"
                for attempt in range(100):
                    sample = values(r, lang)
                    fields = [label]
                    if i % 3 == 1:
                        group = PEERS[label]
                        shift = 1 + (i // 3) % (len(group) - 1)
                        fields.append(group[(group.index(label) + shift) % len(group)])
                        r.shuffle(fields)
                    family = ("single", "pair", "contrast")[i % 3]
                    text = r.choice(PREFIX[lang])
                    spans = []
                    components = []
                    for pos, key in enumerate(fields):
                        if pos:
                            # A period can share a SentencePiece token with the last digit.
                            text += "\n"
                        which = index if key == label else r.randrange(len(phrases[key]))
                        variant = phrases[key][which]
                        components.append(f"{key}-{which + 1:02}")
                        before, after = variant[lang].split("@")
                        text += before
                        start = len(text)
                        text += sample[key]
                        spans.append(dict(start=start, end=len(text), label=key))
                        text += after
                    if i % 3 == 2:
                        neg = r.choice([j for j, t in enumerate(NEGATIVES) if "#" in t[column]])
                        components.append(f"ordinary-{neg}")
                        text += "\n" + NEGATIVES[neg][column].replace("#", digits_for_order(r))
                    if add(text, spans, family, label, template_id, components):
                        break
                else:
                    raise ValueError(f"Exhausted unique templates for {label}")
        if lang == "en":
            for label, key in LOG_KEYS.items():
                for _ in range(4):
                    value = values(r, lang)[label]
                    prefix = f"WARN config {key} = "
                    span = dict(start=len(prefix), end=len(prefix) + len(value), label=label)
                    add(prefix + value + " status=500", [span], "log", label, f"log-{key}", [f"log-{key}"])
        for j, family in enumerate(NEGATIVES):
            for _ in range(10):
                for attempt in range(100):
                    text = family[column].replace("#", digits_for_order(r)).replace(
                        "%", f"{r.randint(1,28):02}/{r.randint(1,12):02}/2030").replace(
                        "~", f"{r.randint(1,12):02}/{r.randint(27,39)}")
                    if add(text, [], "negative", components=[f"ordinary-{j}"]):
                        break
                else:
                    raise ValueError("Exhausted negative variants")
    r.shuffle(rows)
    return rows


def digits_for_order(r):
    return str(r.randrange(100000, 1000000))


HOLDOUT_NEGATIVES = {
    "validation": (("Inventory count", "वस्तुओं की गिनती", "Stock ki ginti", "Stock की गिनती"),
                   ("Library shelf", "पुस्तकालय की शेल्फ़", "Library ki shelf", "पुस्तकालय की shelf")),
    "test": (("The crowd numbered", "दर्शकों की संख्या थी", "Darshakon ki sankhya thi", "Audience की संख्या थी"),
             ("The recipe calls for this many grams", "इतने ग्राम आटा चाहिए", "Itne gram aata chahiye", "आटे का वजन grams में")),
}


def holdout(split, seed, forbidden):
    """Use dedicated scenarios and reject values already used in another split."""
    r = random.Random(f"{seed}-{split}")
    rows = []
    with (DATA / "templates/synthetic_validation_fields.csv").open(encoding="utf8") as f:
        fields = list(csv.DictReader(f, delimiter="|"))
    with (DATA / "templates/synthetic_test_phrases.csv").open(encoding="utf8") as f:
        pairs = list(csv.DictReader(f, delimiter="|"))
    for col, lang in enumerate(LANGS):
        for j, item in enumerate(fields if split == "validation" else pairs):
            if split == "validation":
                keys = [item["label"]]
                title = ("Review queue", "समीक्षा सूची", "Jaanch ki list", "समीक्षा सूची")[col]
                field = item["en" if lang == "mixed" else lang]
                phrase = f"{title} / {field} : @"
            else:
                keys = item["labels"].split()
                phrase = item[lang]
            parts = phrase.split("@")
            assert len(parts) == len(keys) + 1
            for _ in range(2):
                spans = []
                text = parts[0]
                for key, suffix in zip(keys, parts[1:]):
                    for attempt in range(200):
                        value = values(r, lang)[key]
                        if value not in forbidden:
                            break
                    else:
                        raise ValueError(f"Cannot find unseen {key}")
                    spans.append(dict(label=key, start=len(text), end=len(text)+len(value)))
                    text += value + suffix
                template = f"{split}-{j}"
                rows.append(dict(text=text, entities=spans, language=lang, source="cld_synthetic",
                                 split=split, components=[template], template_id=template,
                                 template_family="form" if split == "validation" else "dialogue",
                                 primary=keys[0]))
                forbidden.update(text[s["start"]:s["end"]] for s in spans)
        for j, prompts in enumerate(HOLDOUT_NEGATIVES[split]):
            for number in r.sample(range(1000, 9999), 4):
                rows.append(dict(text=f"{prompts[col]} {number}", entities=[], language=lang,
                                 source="cld_synthetic", split=split, primary=None, template_id=None,
                                 template_family="negative", components=[f"{split}-negative-{j}"]))
    r.shuffle(rows)
    return rows


def generate_splits(seed=42):
    train = generate(seed)
    forbidden = {row["text"][s["start"]:s["end"]] for row in train for s in row["entities"]}
    return {"train": train, "validation": holdout("validation", seed, forbidden),
            "test": holdout("test", seed, forbidden)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for split, rows in generate_splits(args.seed).items():
        path = OUT / f"synthetic_{split}.jsonl"
        with path.open("w", encoding="utf8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(path, len(rows), Counter(row["language"] for row in rows))
