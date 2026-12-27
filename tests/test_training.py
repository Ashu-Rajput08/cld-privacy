"""Check the bundled Colab code and validation metric."""
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Phase6Tests(unittest.TestCase):
    def test_notebook_sources(self):
        nb = json.loads((ROOT/"notebooks/archive/baseline.ipynb").read_text(encoding="utf8"))
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code"]
        for source in code:
            compile(source, "cell", "exec")
        for name in ("balance.py","train.py"):
            self.assertIn((ROOT/"training"/name).read_text(encoding="utf8"),"".join(code))
        self.assertNotIn("test.jsonl","".join(code))

    def test_entity_scoring(self):
        import sys
        sys.path.insert(0,str(ROOT/"training"))
        try:
            from train import spans, scores
        except ModuleNotFoundError as e:
            if e.name in ("torch","transformers"):
                self.skipTest("Requires training packages")
            raise
        finally:
            sys.path.pop(0)
        tags = ["O","B-A","I-A","B-B","I-B"]
        self.assertEqual(spans([-100,1,2,1,4,0,2,-100],tags),
                         {("A",1,3),("A",3,4),("B",4,5),("A",6,7)})
        self.assertEqual(scores(1,2,3)["f1"],0.4)
        self.assertEqual(scores(0,0,0)["f1"],0)
