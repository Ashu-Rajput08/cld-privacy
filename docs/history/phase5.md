# Phase 5 combined corpus

Use only the three JSONL files in `data/processed/phase5/`. Train on train.jsonl, tune on validation.jsonl and keep test.jsonl sealed for final scoring. The optional inspection file `data/processed/synthetic.jsonl` contains the synthetic subset of all three. Never concatenate it or the earlier pilot into training.

| Source | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| CLD | 20,000 | 2,500 | 2,500 | 25,000 |
| Maskara | 8,000 | 1,000 | 1,000 | 10,000 |
| NVIDIA Nemotron | 5,600 | 700 | 700 | 7,000 |
| Gretel English | 4,000 | 500 | 500 | 5,000 |
| OpenPII English | 2,400 | 300 | 300 | 3,000 |
| Rows | 40,000 | 5,000 | 5,000 | 50,000 |
| Annotated spans | 69,912 | 6,826 | 9,593 | 86,331 |

[Audit counts, source revisions and SHA-256 hashes](../../data/audits/phase5_audit.json) · [Source credits and terms](../../data/README.md#source-notices) · [Label map](../../data/label_map.csv)

## How this version was built

- The synthetic subset includes the seeded pilot, extra values and combinations from the same template bank, and expanded split-specific forms and dialogues. There are 6,250 rows per synthetic language group. Holdout values are reserved before filling the training quota.
- The four upstream downloads use training splits only. We cache three full training shards and 6,000 OpenPII English candidates starting at row 250000. No external benchmark or upstream test rows were consumed. The earlier 400 exploratory rows were not appended as a separate source.
- Keep at most one excerpt per external record. For longer inputs select a window around a target, move boundaries to avoid cutting labeled spans, and record the zero-based source row and character offset. Map selected labels, join adjacent name/address parts, separate Indian postal codes and strip some field prefixes. Exclude suspect annotations, likely unmarked fields, overlaps, tokenizer failures, and external rows with no mapped labels. Unmapped source categories do not automatically become CLD entities.
- Group by Maskara template family, provider document type when available, or normalized masked pattern. Assign groups by deterministic hash, then fill source quotas using accepted rows. A quota rejection is not a data defect. This purposive sample does not reflect population frequencies.
- Spans use Python character offsets with exclusive ends. Remove outer token whitespace when projecting back to the original text. The local MiniLM tokenizer found no unknown tokens, no unresolved boundaries and no inputs above 128 tokens including special tokens.
- No exact cross-split overlap in normalized text, recorded groups, masked patterns, document hashes, or annotated strings (raw and NFKC case-folded with collapsed whitespace). This cannot rule out paraphrases or related source templates. Excluding repeated short codes and common names can change the difficulty of the holdouts.

## Training weights

Every training span has a loss_weight equal to 1,747.8 divided by its category's training count. Validation and test remain unweighted. Each of the 40 categories contributes 12,766.475 total token weight across one full pass through training. This preserves the original total weight of 510,659 entity tokens. Individual batches can still be uneven.

For Phase 6, sample uniformly and call bio_targets in [balance.py](../../training/balance.py) with the training row, fast tokenizer offsets and train.balance.entity_scale from the audit JSON. This divides each span's scaled weight among its subtokens and leaves ordinary tokens at 1. Map BIO strings to class IDs and None to -100. Pad with -100 and zero weight. Pass the logits, labels and weights to weighted_loss. The default Transformers loss ignores the extra field. Use ordinary unweighted metrics for evaluation.

## Language review

The [review table](../../data/maskara_languages.csv) covers all 259 distinct Maskara contexts after removing annotated values, titles, numbers and punctuation. The audit checks every pattern and its occurrence count. Each row stores its previous tag and the basis for its new tag. This is a review of shared wording, not independent native-speaker verification of each row.

Of 9,625 previously unassigned examples, 2,144 have English phrases, 4,404 have English field names, 633 have Roman Hindi or Hinglish and 2,444 are language-neutral (zxx). All 375 previously tagged Hinglish examples matched that grouping. Exclude neutral examples from language-specific metrics. Report English field names separately from prose when measuring sentence understanding.

## Limits for evaluation

Training has 12,920 PERSON spans and 568 CARD_EXPIRY spans. Report per-label recall and macro F1. Track false positives on independent negatives, since the 2,920 explicit negatives in this corpus all come from CLD. Validation uses synthetic review forms while test uses paired scenarios, so scores may differ by format. No model accuracy has been measured.

Automated filters cannot guarantee complete or correct source labels. Review licensing and individual examples before publishing any data. Raw and processed folders are Git-ignored.

## Local reproduction

Use Python 3.13 with PyArrow 22.0.0, PyTorch 2.9.0, Transformers 4.57.1, Tokenizers 0.22.2, huggingface-hub 0.36.2, SentencePiece 0.2.1 and Protobuf 6.33.6. The local tokenizer files belong under `.cache/minilm` from Microsoft Multilingual-MiniLM-L12-H384 revision 6e8c1ec6b4ec4e3fc6eb7d2cd834fcd582b61daf. Use the [developer environment](../DEVELOPMENT.md) and install the preparation dependencies there. Run from the repository root. Rebuilding replaces local Phase 5 outputs.

```powershell
python training/fetch_sources.py
$env:HF_HUB_OFFLINE = '1'
python training/prepare_dataset.py
python training/audit_dataset.py
python training/preflight.py --local
python training/package_preflight.py
python -m unittest discover -s tests -v
```

The fetcher resumes from cached files after rate limits. The audit verifies the default build and writes only aggregate counts, checksums and revisions to the tracked report.


## Preflight

The rebuild excludes malformed Maskara field boundaries, numeric-only external addresses, PINs outside the selected 4–6 digit format and invalid card shapes. Masked cards remain in scope. Replacing rejected examples changed split membership and the Maskara counts. Use the current hashes for all comparisons.

The local check uses a randomly initialized model of the same size. The Colab notebook loads the pinned pretrained encoder and checks gradients on training data without updating weights. Upload only the matching private cld_preflight.zip when prompted. Regenerate the notebook and archive together after any change to data or training helpers. The test file stays local.
