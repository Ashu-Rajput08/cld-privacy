# Early source review and pilot generation

## Phase 5 combined dataset

Use the three files in `data/processed/phase5/` for the current experiment. See [preparation and audit notes](../../docs/history/phase5.md) and [measurements](../../data/audits/phase5_audit.json). The standalone synthetic export and prior pilot files overlap these splits and must never be appended.

## Phase 4 synthetic data

Run `python training/generate_synthetic.py` from the repository root. The default seed is 42. The command replaces three local JSONL files under `data/processed/` (ignored by Git). Use `python -m unittest discover -s tests -v` to check the generator. See [the repeat audit](../../docs/history/synthetic_audit.md) for the actual files and tokenizer checks.

| File | Rows | Role |
| --- | ---: | --- |
| synthetic_train.jsonl | 7,228 | Training candidates from [20 phrases per label per language](../../data/templates/synthetic_phrases.csv), pairs, contrasts, logs and negatives |
| synthetic_validation.jsonl | 352 | Separate [review form fields](../../data/templates/synthetic_validation_fields.csv) and negatives for development |
| synthetic_test.jsonl | 192 | Separate [paired scenarios](../../data/templates/synthetic_test_phrases.csv) and negatives reserved for the pilot test |

Keep the split assignment and all translations together. Do not randomly repartition these files. Freeze evaluation rows before tuning. Changing the generator or seed can also change the holdouts. Compare future imported rows against reserved texts and scenarios during Phase 5.

Each pipe-separated phrase uses @ for each annotated value in order. JSONL fields include text, language, split, source, template_family, primary, template_id, components and entities. Components identify the constituent templates including secondary phrases. The primary field is for balancing only. Use every entity span for training. Offsets are zero-based Python Unicode indices with an exclusive end. Exclude outer whitespace when projecting token offsets back to text. Never strip characters from the original text before applying the offsets.

All values are fictional and some could coincidentally match real identifiers. Never submit them to real systems. Some formats use deliberate invalid checksums, masked digits, or example domains. Evaluate format validators separately with appropriate fixtures.

## Phase 3 sample review

Run `python training/sample_data.py` from the repository root to refresh public samples, then `python training/audit_samples.py` to reproduce the offline report. Both use the standard library. The downloader uses live train splits. Check the revisions and sample hashes in [audit.json](../../data/audits/audit.json) before comparing runs. Raw rows and card snapshots stay under ignored `data/raw/`. Keep them out of commits. No evaluation splits were used.

## What the sample supports

100 rows per source, 2,450 annotations. These are convenience samples, not random estimates of accuracy. Maskara and Nemotron start at row zero, Gretel uses the first English matches and OpenPII uses an English block starting at offset 250000. The first OpenPII block was Bulgarian. 

| Source | Spans | Action before training |
| --- | ---: | --- |
| Maskara | 199 | Remove one duplicate, inspect one overlap and one whitespace boundary. Review field prefixes inside ID spans. Of 41 hi-IN rows, none uses Devanagari. Only three of all 100 rows have explicitly Hinglish template names. Check actual language manually. |
| Nemotron | 622 | Three span values disagree with the document after converting nine non-string values to text. Quarantine inconsistent records. All sampled locales are US. |
| Gretel | 694 | Review two overlapping annotations and five unannotated documents. Filter English explicitly. |
| OpenPII | 935 | All values match their offsets. Trim three whitespace boundaries with corrected offsets. Reconstruct names and addresses from parts. |

All offsets were in bounds. Gretel and Maskara do not supply independent span values for equality checks. Empty annotations can be valid negatives. Manually check them before assigning outside labels. No sampled row contains Devanagari. Add independently reviewed Hindi, Romanized Hinglish and mixed-script examples across all 40 categories.

## Label decisions

[label_map.csv](../../data/label_map.csv) lists candidate aliases separated by pipes. Empty fields indicate no selected mapping. Counts are raw source spans, including parts and flagged annotations. Unmapped source labels are recorded separately. Never turn generic dates into dates of birth or card expiry, tax IDs into PAN, or generic cookies into access tokens without context. Exclude ambiguous records from automatic conversion until reviewed. Use end-exclusive character offsets and non-overlapping labels for BIO. Keep explicit postal codes separate from addresses.

26 targets have candidate spans. Generate examples for the other 14 first, then supplement low-count classes such as API keys. Use fictional, nonfunctional credentials. Reserve separate template families for testing.

- Indian identifiers — VOTER_ID, IFSC, GSTIN, ABHA, UAN, PRAN, RATION_CARD, TAN.
- Other gaps — CARD_EXPIRY, ACCESS_TOKEN, JWT, PRIVATE_KEY, OTP, STUDENT_ID.
