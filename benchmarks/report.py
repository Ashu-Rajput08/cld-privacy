"""Render the aggregate comparison. No access to raw text or model required."""
import json
from pathlib import Path

NAMES = {"model":"MiniLM", "rules":"Rules", "hybrid":"MiniLM + rules"}


def pct(value):
    return f"{100*value:.2f}%"


def render(data):
    systems = data["systems"]
    lines = [
        "# Held-out benchmark · CLD Privacy 0.1.0",
        "",
        "Each system saw the same 5,000 examples with 9,593 annotated spans and 40 categories. "
        "The test split was reserved during training and rule development. Prior automated audits used it for leakage and data-quality checks.",
        "",
        "## Exact matches",
        "",
        "| System | Precision | Recall | Micro F1 | Macro F1 | Correct | Extra | Missed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key,name in NAMES.items():
        r = systems[key]
        m = r["micro"]
        lines.append(f'| {name} | {pct(m["precision"])} | {pct(m["recall"])} | {pct(m["f1"])} | '
                     f'{pct(r["macro_f1"])} | {m["tp"]:,} | {m["fp"]:,} | {m["fn"]:,} |')
    d = data["model_to_hybrid"]
    lines += ["", "Exact matches require the same character boundaries and category. A wrong type or boundary counts as both a miss and an extra prediction. Macro F1 averages all 40 categories, including categories unsupported by the standalone rules.",
              "", f'Adding rules gained {d["correct_added"]} correct matches and lost {d["correct_lost"]}. '
              f'It removed {d["false_removed"]} incorrect predictions and introduced {d["false_added"]}.',
              "", "## Redaction coverage", "",
              "| System | Fully covered | Partially visible | Entirely visible | Harmless rows flagged |",
              "|---|---:|---:|---:|---:|"]
    for key,name in NAMES.items():
        r = systems[key]
        lines.append(f'| {name} | {r["micro"]["support"]-r["exposed"]:,} | {r["partial"]:,} | '
                     f'{r["fully_missed"]:,} | {r["flagged"]} / {r["negatives"]} |')
    lines += ["", "Coverage counts annotated values whose non-space characters would all be masked, regardless of predicted type. Extra redactions within positive rows do not count toward the harmless-row statistic. All 260 negative rows are synthetic."]
    lines += ["", "## Interpretation of this frozen run", "",
              "MiniLM and the hybrid tie at 92.92% micro F1 to two decimal places. Rules alone achieve high precision with limited coverage. The hybrid fully covers two additional entities while leaving 149 partly visible and 80 entirely visible.",
              "", "A follow-up inspection of the 260 negative rows found all 209 hybrid false alarms were OTP predictions on ordinary quantities such as ingredient weights and crowd counts. These errors cluster in seven repeated sentence patterns. The 80.38% rate on this slice is a warning about those contexts, not an estimate of general user traffic. No detection rules or model weights were changed in response."]
    for group,title in (("language","Language group"),("source","Data source"),("per_label","Category")):
        lines += ["",f"## {title} comparison","",
                  f"| {title} | Gold spans | MiniLM F1 | Rules F1 | Hybrid F1 | Hybrid precision | Hybrid recall |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for k in sorted(systems["hybrid"][group]):
            entries = [systems[mode][group][k] for mode in NAMES]
            m,r,h = [e.get("micro",e) for e in entries]
            lines.append(f'| {k} | {h["support"]:,} | {pct(m["f1"])} | {pct(r["f1"])} | '
                         f'{pct(h["f1"])} | {pct(h["precision"])} | {pct(h["recall"])} |')
    lines += ["","Group scores pool the spans in that group. The zxx group contains language-neutral text. Language and source are correlated. Hindi and mixed-script examples are synthetic. A small or repetitive benchmark may overstate generalization.",
              "", "## Reproduction", "",
              "With CLD installed and local data in place, run from the repository root using the original Phase 7.1 ZIP.",
              "", "```powershell",
              'python benchmarks/evaluate.py "$HOME/Downloads/cld_epoch_3.zip"',
              "python benchmarks/report.py",
              "```","",
              "The evaluator checks the Phase 7.1 ZIP against the Phase 8 comparison and the test bytes against the earlier audits. It runs the model once, supplies empty model predictions to the same rule engine for rules alone, and applies the engine to the original predictions for the hybrid. No model or rule parameters are fitted.",
              "", "See [aggregate metrics, versions and checksums](results.json). Future changes based on these results require a fresh holdout for independent evaluation."]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    Path("benchmarks/README.md").write_text(render(json.loads(Path("benchmarks/results.json").read_text())),encoding="utf8")
