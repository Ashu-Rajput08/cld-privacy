import csv
import json
import re
import unittest
from collections import Counter

from training.generate_synthetic import DATA, LANGS, generate, generate_splits, load_phrases


class SyntheticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = generate_splits()
        cls.rows = cls.splits["train"]
        with (DATA / "label_map.csv").open(encoding="utf8") as f:
            cls.labels = {row["cld"] for row in csv.DictReader(f)}

    def test_coverage(self):
        self.assertEqual(len(self.labels), 40)
        counts = Counter((x["language"], x["primary"]) for x in self.rows
                         if x["template_family"] != "log")
        for lang in LANGS:
            self.assertEqual(counts[lang, None], 200)
            for label in self.labels:
                self.assertEqual(counts[lang, label], 40)

    def test_balance_and_format_variation(self):
        counts = Counter()
        prefixes = {key:set() for key in ("IFSC","API_KEY","ACCESS_TOKEN","PAYMENT_CARD","IBAN","SWIFT_BIC")}
        negatives = set()
        for row in self.rows:
            if not row["entities"]:
                negatives.add(re.sub(r"\d+", "#", row["text"]))
            for s in row["entities"]:
                label = s["label"]
                counts[label] += 1
                if label in prefixes:
                    prefixes[label].add(row["text"][s["start"]:s["end"]][:4])
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 4)
        self.assertGreaterEqual(len(negatives), 80)
        for label, forms in prefixes.items():
            self.assertGreaterEqual(len(forms), 4, label)

    def test_splits(self):
        used, values, texts = set(), set(), set()
        for split, rows in self.splits.items():
            self.assertTrue(all(r["split"] == split for r in rows))
            for lang in LANGS:
                labels = {s["label"] for r in rows if r["language"] == lang for s in r["entities"]}
                self.assertEqual(labels, self.labels)
            current = {k for r in rows for k in r["components"]}
            self.assertTrue(used.isdisjoint(current))
            used.update(current)
            current_values = {r["text"][s["start"]:s["end"]] for r in rows for s in r["entities"]}
            self.assertTrue(values.isdisjoint(current_values))
            values.update(current_values)
            for r in rows:
                self.assertNotIn(r["text"], texts)
                texts.add(r["text"])

    def test_rendered_templates(self):
        phrases = load_phrases()
        used = set()
        for row in self.rows:
            label = row["primary"]
            if not label or row["template_family"] == "log":
                continue
            index = int(row["template_id"].split("-")[-1]) - 1
            lang = row["language"]
            span, = [s for s in row["entities"] if s["label"] == label]
            text = row["text"]
            restored = text[:span["start"]] + "@" + text[span["end"]:]
            self.assertIn(phrases[label][index][lang], restored)
            used.add((label, index, lang))
        self.assertEqual(len(used), 3200)
        for label, variants in phrases.items():
            for lang in LANGS:
                normalized = {re.sub(r"[^\w@\u0900-\u097f]", "", v[lang].casefold())
                              for v in variants}
                self.assertEqual(len(normalized), 20, (label, lang))

    def test_offsets_and_scripts(self):
        for row in (r for rows in self.splits.values() for r in rows):
            text = row["text"]
            context = ""
            cursor = 0
            spans = row["entities"]
            if row["primary"]:
                self.assertIn(row["primary"], [s["label"] for s in spans])
            else:
                self.assertEqual(spans, [])
            for span in spans:
                a, b = span["start"], span["end"]
                self.assertTrue(cursor <= a < b <= len(text))
                self.assertIn(span["label"], self.labels)
                value = text[a:b]
                self.assertEqual(value, value.strip())
                if span["label"] in {"OTP", "PIN", "CVV", "UAN", "PRAN", "POSTAL_CODE"}:
                    self.assertTrue(value.isdigit())
                if span["label"] == "PRIVATE_KEY":
                    self.assertTrue(value.endswith("-----END PRIVATE KEY-----"))
                context += text[cursor:a]
                cursor = b
            context += text[cursor:]
            self.assertNotIn("@", context)
            self.assertEqual(bool(re.search("[अ-ह]", context)), row["language"] in ("hi", "mixed"), context)
            self.assertEqual(bool(re.search("[a-zA-Z]", context)), row["language"] != "hi", context)

    def test_unique_and_reproducible(self):
        self.assertEqual(len({r["text"] for r in self.rows}), len(self.rows))
        self.assertEqual(self.rows, generate())
        self.assertNotEqual(self.rows, generate(seed=43))
