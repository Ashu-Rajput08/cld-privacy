# Phase 8 local comparison

[Full per-label results and hashes](../../benchmarks/development.json) use keys 7 and 71 for Phase 7 and 7.1 respectively. Both checkpoints ran on CPU. The model-only results reproduce the validation and challenge micro scores from Colab. Model weights are unchanged.

| System | Validation precision | Recall | Macro F1 | Micro F1 | Exposed / 6,826 | Challenge micro F1 | Challenge negatives flagged / 160 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Phase 7 | 91.55% | 95.06% | 93.99% | 93.27% | 181 | 54.83% | 85 |
| Phase 7 hybrid | 92.45% | 95.27% | 94.94% | 93.84% | 181 | 91.43% | 12 |
| Phase 7.1 | 88.64% | 95.58% | 94.99% | 91.98% | 171 | 76.73% | 16 |
| Phase 7.1 hybrid | 92.63% | 95.59% | 95.51% | 94.09% | 170 | 96.10% | 5 |

Prefer Phase 7.1 hybrid for final evaluation. Its validation precision improves primarily through fewer extra detections. Exact entity matches increase by one over Phase 7.1 alone. Exposed counts mark annotated spans with any non-space character outside predicted redactions. A wrong category or a wider redaction can fail exact matching while still covering the sensitive text.

Both validation and challenge errors informed rule changes, including ordinary number cues and numbered heading suppression. The challenge covers four categories and repeated synthetic wording. Treat both results as development measurements. Freeze the selected policy before scoring the reserved test data. No test predictions were generated here.

## Shared policy

- [MiniLM](../../src/cld/minilm.py) uses all 40 BIO categories and overlapping 128-token windows. It trims whitespace and joins predictions across window boundaries. Context-dependent labels such as names and addresses rely on the model.
- [Rules](../../src/cld/hybrid.py) add distinctive formats and nearby English, Hindi and Roman Hindi cues. Ordinary references and short numbered headings can suppress model findings. This can miss a real identifier in ambiguous context. Overlaps take the union of character ranges and the higher-priority label. This can redact extra text.
- [Checksums](../../src/cld/checksums.py) support additional card, Aadhaar and IBAN detections via Luhn, Verhoeff and mod 97. They cannot establish that a number was issued. A failed checksum does not veto a prediction. A checksum alone cannot replace an overlapping model detection.
- The tool reports exact character span and class matches. Negative rows have no annotated entities. Their flagged count excludes extra predictions in otherwise positive rows.

## Reproduce

From the project root, with CLD and local data installed, run the following in PowerShell. The file names reflect the original Downloads directory. Verify hashes when using other copies.

```powershell
python benchmarks/compare.py "$HOME/Downloads/cld_epoch_300.zip" "$HOME/Downloads/cld_epoch_3.zip"
python -m unittest discover -s tests
```

The first argument is Phase 7 and the second is Phase 7.1. Optional `--cache` stores predicted labels and offsets in the ignored .cache folder and checks input hashes. Omit it when changing inference code. No Drive, Colab or training is required.
