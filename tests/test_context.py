import hashlib
import json
from pathlib import Path
import re
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data"
ARCHIVE = DATA/"processed/cld_phase71.zip"


def patterns(rows):
    result = set()
    for row in rows:
        text = row["text"]
        for s in reversed(row["entities"]):
            text = text[:s["start"]]+" @ "+text[s["end"]:]
        result.add(" ".join(re.sub(r"\d+", "#", text.casefold()).split()))
    return result


class Phase71Tests(unittest.TestCase):
    def test_notebook(self):
        nb = json.loads((ROOT/"notebooks/training.ipynb").read_text(encoding="utf8"))
        cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code"]
        for cell in cells:
            compile(cell,"cell","exec")
        self.assertIn("SAVE_TO_DRIVE = False",cells[1])
        self.assertIn("challenge.jsonl",cells[2])
        self.assertIn('summary["challenge"]',cells[-1])
        self.assertNotIn("test.jsonl","".join(cells))
        if ARCHIVE.exists():
            self.assertIn(hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),cells[2])

    @unittest.skipUnless(ARCHIVE.exists(),"Build Phase 7.1 locally first")
    def test_blind_challenge(self):
        with ZipFile(ARCHIVE) as z:
            self.assertEqual(set(z.namelist()),{"train.jsonl","validation.jsonl","challenge.jsonl","phase71_audit.json"})
            self.assertEqual(z.read("validation.jsonl"),(DATA/"processed/phase5/validation.jsonl").read_bytes())
            report = json.loads(z.read("phase71_audit.json"))
            baseline = json.loads((DATA/"audits/phase71_baseline.json").read_bytes())
            self.assertEqual(report["challenge"]["sha256"],baseline["challenge_sha256"])
            groups = {}
            for key in ("train","validation","challenge"):
                raw = z.read(key+".jsonl")
                self.assertEqual(hashlib.sha256(raw).hexdigest(),report[key]["sha256"])
                rows = [json.loads(line) for line in raw.splitlines()]
                self.assertTrue(all(r["split"]==key for r in rows))
                groups[key] = patterns(rows)
            self.assertTrue(groups["challenge"].isdisjoint(groups["train"]|groups["validation"]))
            self.assertEqual(sum(not r["entities"] for r in rows),160)
            self.assertEqual(report["changes"]["additional_negatives"],640)
            self.assertEqual(report["train"]["balance"]["weighted_ratio"],1)
