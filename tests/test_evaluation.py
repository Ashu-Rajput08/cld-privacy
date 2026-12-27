"""Check scoring independently of the checkpoint and any particular test outcome."""
import json
from pathlib import Path
import sys
import unittest

from cld import Finding

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"benchmarks"))
try:
    from evaluate import compare, summarize
finally:
    sys.path.pop(0)


def example(text, label=None):
    return dict(text=text,entities=[dict(start=0,end=len(text),label=label)] if label else [],
                source="fixture",language="en")


class ComparisonTests(unittest.TestCase):
    def test_coverage_is_separate_from_type_and_boundary(self):
        rows = [example("Mira","PERSON"),example("1234","OTP"),example("123","CVV"),example("safe")]
        predictions = [[Finding(0,3,"PERSON")],[Finding(0,4,"PIN")],[],[Finding(0,4,"PERSON")]]
        s = summarize(rows,predictions)
        self.assertEqual((s["partial"],s["fully_missed"],s["exposed"]),(1,1,2))
        self.assertEqual(s["micro"]["fn"],3)
        self.assertEqual(s["micro"]["fp"],3)
        self.assertEqual((s["flagged"],s["negatives"]),(1,1))

    def test_rule_isolation_and_missed_classes(self):
        rows = [example("a@example.org","EMAIL"),example("Mira","PERSON")]
        results,delta = compare(rows,[[],[Finding(0,4,"PERSON")]])
        for k in ("model","rules"):
            self.assertEqual(results[k]["macro_f1"],0.5)
        self.assertEqual(results["rules"]["per_label"]["PERSON"]["tp"],0)
        self.assertEqual(results["model"]["per_label"]["EMAIL"]["tp"],0)
        self.assertEqual(results["hybrid"]["micro"]["tp"],2)
        self.assertEqual(delta["correct_added"],1)

    def test_frozen_result_consistency(self):
        path = ROOT/"benchmarks/results.json"
        if not path.exists():
            self.skipTest("Run evaluation once to generate report")
        report = json.loads(path.read_text())
        phase8 = json.loads((ROOT/"benchmarks/development.json").read_text())
        audit = json.loads((ROOT/"data/audits/phase5_audit.json").read_text())["test"]
        self.assertEqual(report["checkpoint_sha256"],phase8["71"]["checkpoint_sha256"])
        self.assertEqual(report["test_sha256"],audit["sha256"])
        systems = report["systems"]
        for r in systems.values():
            self.assertEqual(r["rows"],5000)
            self.assertEqual(r["micro"]["support"],9593)
            self.assertEqual(r["negatives"],260)
            self.assertEqual(len(r["per_label"]),40)
            self.assertLessEqual(r["exposed"],r["micro"]["fn"])
            for group in ("source","language","per_label"):
                for key in ("tp","fp","fn"):
                    self.assertEqual(sum(v.get("micro",v)[key] for v in r[group].values()),r["micro"][key])
        d = report["model_to_hybrid"]
        for field,kind in (("tp","correct"),("fp","false")):
            self.assertEqual(systems["hybrid"]["micro"][field]-systems["model"]["micro"][field],
                             d[kind+"_added"]-d[kind+("_lost" if kind=="correct" else "_removed")])
