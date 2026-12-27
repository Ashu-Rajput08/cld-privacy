"""Integration checks for the locally generated Phase 5 files."""
from collections import Counter
from pathlib import Path
import json
import unittest

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "data/processed/phase5"


@unittest.skipUnless((DIR / "train.jsonl").exists(), "Build Phase 5 locally first")
class Phase5Tests(unittest.TestCase):
    def test_written_splits(self):
        owners = {}
        texts = set()
        for split, total in (("train", 40000), ("validation", 5000), ("test", 5000)):
            counts = Counter()
            languages = set()
            with (DIR / f"{split}.jsonl").open(encoding="utf8") as f:
                for line in f:
                    row = json.loads(line)
                    self.assertEqual(split, row["split"])
                    text = row["text"]
                    self.assertNotIn(text, texts)
                    texts.add(text)
                    counts[row["source"]] += 1
                    for component in row["components"]:
                        self.assertEqual(owners.setdefault(("component",component),split),split)
                    end = 0
                    for span in row["entities"]:
                        a,b = span["start"],span["end"]
                        self.assertTrue(end <= a < b <= len(text))
                        self.assertEqual(owners.setdefault(("value",text[a:b]),split),split)
                        end = b
                        if row["source"] == "cld_synthetic":
                            languages.add((row["language"],span["label"]))
            self.assertEqual(len(languages), 160)
            self.assertEqual(sum(counts.values()), total)
            self.assertEqual(counts["cld_synthetic"], total//2)
            self.assertEqual(len(counts),5)
