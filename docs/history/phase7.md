# Phase 7 training revision

The [validation replay](../../data/audits/phase7_errors.json) uses the downloaded epoch 3 model on the original validation split. Each miss or extra prediction is grouped by category, source and overlap. A wrong category with identical boundaries counts on both sides. Partial matches overlap a labeled span but have different boundaries. An unmatched prediction can also reflect an incomplete annotation.

| Validation observation | Evidence from training and proposed change |
| --- | --- |
| 209 national IDs predicted as Aadhaar | All 209 came from Maskara. Training had 1,558 Maskara Aadhaar spans and zero Maskara national IDs. All 580 CLD national IDs used the same 000 prefix and hyphens. Add SSNs with spaces, hyphens and no separators alongside 12-digit Aadhaar examples. |
| 34 partial licence matches on Maskara | Zero Maskara licences in training. The original synthetic licence always used two letters and 13 digits. Add alternative groupings and paired licence and national ID examples. |
| 28 access tokens predicted as API keys | Maskara mapped token fields to API_KEY. Map 62 bare values following Authorization Bearer and 59 following Token to ACCESS_TOKEN. Treat the generic token field as a labeling assumption. Drop 157 records with Bearer inside the value to avoid conflicting boundaries or labels. Pair keys and tokens drawn from the same fictional string generator. |
| 381 unmatched address, 288 person and 39 CVV predictions on CLD examples | Synthetic validation uses many numbered forms. Add neutral headings, ordinary counts, references, city-only contexts, and fields with recipients, addresses and postal codes. The aggregate counts alone cannot prove which wording caused each error. |

See the [build audit](../../data/audits/phase7_audit.json). The original splits remain in place. Only the revised training copy receives new rows and recalculated weights. The builder uses the held-out files for automated duplicate exclusions. The test file is excluded from the archive and has received no model predictions. The validation set informed this revision, so its scores are development metrics.

## Reproduce from the project root

Use the same dependencies and tokenizer as [Phase 5](phase5.md). The diagnostic step requires the original model ZIP. All other steps use local files.

```powershell
$env:HF_HUB_OFFLINE = "1"
python -X utf8 training/diagnose.py "$HOME/Downloads/cld_epoch_3.zip"
python -X utf8 training/augment_contrasts.py
python training/package_training.py --phase7
python -m unittest discover -s tests
```

## Compare runs

Upload [contrasts.ipynb](../../notebooks/archive/contrasts.ipynb) to a fresh T4 runtime. Run all and choose the private `data/processed/cld_phase7.zip`. Drive is off. Save the printed best ZIP and metrics.json in a separate local folder before disconnecting.

Start from the original Microsoft checkpoint with the same three epochs, seed, batch size and learning rates. More rows mean more optimizer steps. Compare macro F1 (87.20%), micro F1 (84.01%), recall (90.58%), per-label precision and recall, and negative rows flagged (5 of 260). Watch for regressions in Aadhaar recall and in previously strong categories. Keep the Phase 6 model until the comparison is complete. No gain is assumed in advance.
