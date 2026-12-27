# Phase 4 repeat audit

**Ready for Phase 5 data preparation.** This audit covers the three generated files only. [Machine-readable measurements, label counts and hashes](../../data/audits/synthetic_audit.json) identify the seed-42 snapshot. No model was trained.

| Training metric | Earlier run | Current run |
| --- | ---: | ---: |
| Unique rows | 4,828 | 7,228 |
| Annotated spans | 5,804 | 8,508 |
| Minimum to maximum spans per label | 80–672 | 212–216 |
| Distinct person strings / mentions | 125 / 672 | 195 / 212 |
| Negative rows / patterns after digit masking | 480 / 24 | 800 / 80 |
| Unresolved tokenizer boundaries | 42 | 0 |
| Maximum sequence length | 84 | 110 |

## What changed

- All 40 labels receive 40 primary training examples per language, plus related secondary mentions and 28 English logs. Peer rotation replaces the fallback to PERSON. Preserve the planned emphasis on underrepresented labels when blending external data.
- The old fixed prefixes now appear on 66 of 216 API keys and 61 of 216 access tokens. No training card starts with 0000 and no IFSC starts with TEST0. The generator varies lengths and formats. Synthetic artifacts remain, such as deliberately invalid IBAN check digits, example domains and restricted phone formats.
- Replaced unsuitable birth-date and username prompts, added category-specific contexts, fixed the reported Hindi agreement and case issues, and expanded negative prompts. Automated script checks passed. This was a targeted language review. Some administrative phrasing repeats, and fluent speakers should review the final mix.
- Removed problematic punctuation adjacent to placeholders and separated paired prompts with line breaks. With the cached MiniLM fast tokenizer, 1,066 of 9,148 spans align exactly, and 8,082 match after trimming only outer whitespace. No unknown tokens or sequences above 128 tokens across the files. Keep punctuation-rich cases in independent evaluation. This does not solve arbitrary punctuation handling in production.

## Split review

The prior random split simulation reused 432 of 433 positive test primary IDs. The new pilot reserves separate forms for validation and paired scenarios for testing before sampling. Each holdout covers all 40 categories in all four language groups, with two spans per category per language and 32 all-negative rows. The audit compares all three pairs of splits. Zero overlap for entire texts, exact entity strings, component IDs and normalized texts with labeled spans replaced and digit runs masked. This is an exact comparison, not a semantic plagiarism check.

The files reproduce exactly with the default generator. They share a value generator, so these small holdouts measure specific scenarios only. Keep external benchmarks and independently written challenge cases for generalization testing. Do not tune on test results.

## Reproduce

Run `python training/audit_synthetic.py` for offline structural checks. For full token alignment, use an environment with the Phase 0 dependencies and run `python training/audit_synthetic.py --tokenizer .cache/minilm` with the local tokenizer. The script prints JSON. The saved audit used Transformers 4.57.1. Run `python -m unittest discover -s tests -v` for the additional generation and split tests.
