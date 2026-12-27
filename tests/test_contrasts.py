import hashlib
import json
from pathlib import Path
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/"data/processed/cld_phase7.zip"


class Phase7Tests(unittest.TestCase):
    def test_notebook(self):
        nb = json.loads((ROOT/"notebooks/archive/contrasts.ipynb").read_text(encoding="utf8"))
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code"]
        for source in code:
            compile(source,"cell","exec")
        self.assertIn("SAVE_TO_DRIVE = False","".join(code))
        self.assertNotIn("test.jsonl","".join(code))
        self.assertNotIn("cld_preflight.zip","".join(code))
        if ARCHIVE.exists():
            self.assertIn(hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),"".join(code))

    @unittest.skipUnless(ARCHIVE.exists(),"Build Phase 7 locally first")
    def test_revised_archive(self):
        with ZipFile(ARCHIVE) as z:
            self.assertEqual(set(z.namelist()),{"phase7_audit.json","train.jsonl","validation.jsonl"})
            report = json.loads(z.read("phase7_audit.json"))
            self.assertEqual(report,json.loads((ROOT/"data/audits/phase7_audit.json").read_bytes()))
            self.assertEqual(z.read("validation.jsonl"),(ROOT/"data/processed/phase5/validation.jsonl").read_bytes())
            raw = z.read("train.jsonl")
            self.assertEqual(hashlib.sha256(raw).hexdigest(),report["train"]["sha256"])
            self.assertEqual(len(report["train"]["labels"]),40)
            self.assertEqual(report["train"]["balance"]["weighted_ratio"],1)
            self.assertEqual(len(raw.splitlines()),report["train"]["rows"])
            for r in map(json.loads,raw.splitlines()):
                if r["source"]=="maskara":
                    for span in r["entities"]:
                        if span["label"]=="API_KEY":
                            self.assertNotIn(r["text"][:span["start"]].strip().casefold(),
                                             ("authorization: bearer","token:"))
