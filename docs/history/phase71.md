# Phase 7.1 retraining

Use [the new notebook](../../notebooks/training.ipynb) on a fresh T4 and upload `data/processed/cld_phase71.zip`. Drive access defaults to off. Wait for the challenge comparison before downloading metrics.json and the best model ZIP. Keep them separately from the earlier downloads.

## What changed

The revised training set retains every Phase 7 row and recomputes weights across 46,243 examples. Each language group adds 60 labeled examples per target category and 160 negatives. Ordinary contexts include inventory tags, classroom equipment, receipts and pension office tickets. Some examples combine a sensitive value with a similar-looking ordinary reference. A student's own roll number is sensitive. A lecture hall number is ordinary.

The 5,000 validation rows still select the checkpoint. The 320-row synthetic challenge contains 64 distinct masked patterns, including 40 examples per target category and 160 negatives. Its wording is separate from training. Each positive challenge sentence includes an ordinary distractor. Only the selected checkpoint receives a challenge score. All predicted labels contribute to micro precision. The challenge cannot estimate all-category performance. The original test set stays offline and supplies duplicate exclusion keys only.

## Comparisons

The [Phase 7 challenge baseline](../../data/audits/phase71_baseline.json) comes from the downloaded model with 93.99% validation macro F1. The challenge results were measured after generating the training examples. This model reached 54.83% challenge micro F1 and incorrectly flagged 85 of 160 negatives. The difference in task difficulty and label mix prevents a direct comparison with validation F1. Repeated validation-guided changes can make validation results optimistic. Use the reserved test set once the model and rules are fixed.

Compare Phase 7.1 against Phase 7 on each split separately. Inspect challenge false positives, four-category recall, all-category validation macro F1 and validation negatives (43 of 260). Retain the earlier model pending review.

## Rebuild

With the local Phase 5 and 7 files, cached tokenizer and the [same environment](phase7.md), run the following from the project root.

```powershell
python -X utf8 training/augment_context.py
python -X utf8 training/package_training.py --phase71
python -m unittest discover -s tests
```

The notebook builder verifies the [audit](../../data/audits/phase71_audit.json) and binds the archive by checksum. It refuses to reuse the baseline if the challenge file changes.
