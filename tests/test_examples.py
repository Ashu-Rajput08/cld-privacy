"""The small documentation fixtures stay runnable without a checkpoint."""
from pathlib import Path
import json
import unittest

from cld import Finding, load_filter

ROOT = Path(__file__).resolve().parents[1]


class ExampleTests(unittest.TestCase):
    def test_fictional_fixtures(self):
        rows = json.loads((ROOT/"data/samples/examples.json").read_text(encoding="utf8"))
        rules = load_filter(mode="rules")
        self.assertEqual({r["language"] for r in rows}, {"en","hi","hinglish","mixed"})
        for row in rows:
            with self.subTest(language=row["language"], text=row["text"]):
                actual = rules.detect(row["text"])
                self.assertEqual(actual,tuple(Finding(**s) for s in row["entities"]))
                result = rules.protect(row["text"])
                for hit in actual:
                    self.assertNotIn(row["text"][hit.start:hit.end], result.text)

    def test_notebook_integrity(self):
        for path in (ROOT/"notebooks").rglob("*.ipynb"):
            with self.subTest(path=path.name):
                for cell in json.loads(path.read_bytes())["cells"]:
                    if cell["cell_type"]=="code":
                        self.assertFalse(cell.get("outputs"))
                        compile("".join(cell["source"]),str(path),"exec")
