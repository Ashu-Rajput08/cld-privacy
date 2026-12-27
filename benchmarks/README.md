# Held-out benchmark · CLD Privacy 0.1.0

Each system saw the same 5,000 examples with 9,593 annotated spans and 40 categories. The test split was reserved during training and rule development. Prior automated audits used it for leakage and data-quality checks.

## Exact matches

| System | Precision | Recall | Micro F1 | Macro F1 | Correct | Extra | Missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| MiniLM | 90.41% | 95.57% | 92.92% | 93.96% | 9,168 | 973 | 425 |
| Rules | 98.01% | 31.36% | 47.51% | 45.93% | 3,008 | 61 | 6,585 |
| MiniLM + rules | 90.38% | 95.60% | 92.92% | 93.90% | 9,171 | 976 | 422 |

Exact matches require the same character boundaries and category. A wrong type or boundary counts as both a miss and an extra prediction. Macro F1 averages all 40 categories, including categories unsupported by the standalone rules.

Adding rules gained 3 correct matches and lost 0. It removed 13 incorrect predictions and introduced 16.

## Redaction coverage

| System | Fully covered | Partially visible | Entirely visible | Harmless rows flagged |
|---|---:|---:|---:|---:|
| MiniLM | 9,362 | 151 | 80 | 209 / 260 |
| Rules | 3,013 | 38 | 6,542 | 0 / 260 |
| MiniLM + rules | 9,364 | 149 | 80 | 209 / 260 |

Coverage counts annotated values whose non-space characters would all be masked, regardless of predicted type. Extra redactions within positive rows do not count toward the harmless-row statistic. All 260 negative rows are synthetic.

## Interpretation of this frozen run

MiniLM and the hybrid tie at 92.92% micro F1 to two decimal places. Rules alone achieve high precision with limited coverage. The hybrid fully covers two additional entities while leaving 149 partly visible and 80 entirely visible.

A follow-up inspection of the 260 negative rows found all 209 hybrid false alarms were OTP predictions on ordinary quantities such as ingredient weights and crowd counts. These errors cluster in seven repeated sentence patterns. The 80.38% rate on this slice is a warning about those contexts, not an estimate of general user traffic. No detection rules or model weights were changed in response.

## Language group comparison

| Language group | Gold spans | MiniLM F1 | Rules F1 | Hybrid F1 | Hybrid precision | Hybrid recall |
|---|---:|---:|---:|---:|---:|---:|
| en | 5,526 | 90.63% | 41.90% | 90.56% | 87.80% | 93.50% |
| hi | 1,120 | 95.41% | 43.05% | 95.49% | 92.76% | 98.39% |
| hinglish | 1,772 | 95.71% | 60.59% | 95.87% | 93.65% | 98.19% |
| mixed | 1,120 | 98.55% | 57.00% | 98.59% | 97.22% | 100.00% |
| zxx | 55 | 70.59% | 0.00% | 70.59% | 65.62% | 76.36% |

## Data source comparison

| Data source | Gold spans | MiniLM F1 | Rules F1 | Hybrid F1 | Hybrid precision | Hybrid recall |
|---|---:|---:|---:|---:|---:|---:|
| cld_synthetic | 4,480 | 96.79% | 58.91% | 96.89% | 94.79% | 99.08% |
| gretel | 1,043 | 75.48% | 15.02% | 75.59% | 69.72% | 82.55% |
| maskara | 1,877 | 93.01% | 44.58% | 93.09% | 91.21% | 95.05% |
| nemotron | 1,405 | 96.85% | 40.56% | 96.37% | 95.40% | 97.37% |
| openpii | 788 | 88.38% | 29.99% | 88.38% | 85.70% | 91.24% |

## Category comparison

| Category | Gold spans | MiniLM F1 | Rules F1 | Hybrid F1 | Hybrid precision | Hybrid recall |
|---|---:|---:|---:|---:|---:|---:|
| AADHAAR | 155 | 96.27% | 82.28% | 95.98% | 92.26% | 100.00% |
| ABHA | 112 | 99.56% | 85.71% | 99.56% | 99.12% | 100.00% |
| ACCESS_TOKEN | 112 | 99.12% | 85.71% | 99.12% | 98.25% | 100.00% |
| ADDRESS | 683 | 82.11% | 0.00% | 82.46% | 79.75% | 85.36% |
| API_KEY | 125 | 95.24% | 60.82% | 92.72% | 88.97% | 96.80% |
| BANK_ACCOUNT | 194 | 87.44% | 13.46% | 87.44% | 79.66% | 96.91% |
| CARD_EXPIRY | 112 | 85.45% | 0.00% | 85.45% | 90.10% | 81.25% |
| CVV | 128 | 94.42% | 68.04% | 94.42% | 90.07% | 99.22% |
| DOB | 219 | 99.32% | 0.00% | 99.32% | 98.65% | 100.00% |
| DRIVING_LICENSE | 174 | 79.18% | 0.00% | 79.18% | 71.63% | 88.51% |
| EMAIL | 587 | 99.66% | 99.49% | 99.83% | 99.83% | 99.83% |
| EMPLOYEE_ID | 183 | 89.17% | 0.00% | 89.17% | 82.71% | 96.72% |
| GSTIN | 112 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| IBAN | 125 | 98.41% | 20.14% | 98.41% | 97.64% | 99.20% |
| IFSC | 112 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| IP_ADDRESS | 224 | 95.42% | 91.30% | 95.42% | 93.19% | 97.77% |
| JWT | 112 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| MAC_ADDRESS | 138 | 97.86% | 100.00% | 98.57% | 97.18% | 100.00% |
| MEDICAL_RECORD_ID | 146 | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% |
| NATIONAL_ID | 255 | 87.01% | 21.05% | 87.01% | 83.70% | 90.59% |
| OTP | 112 | 45.75% | 85.71% | 45.75% | 31.09% | 86.61% |
| PAN | 155 | 97.18% | 90.07% | 97.18% | 94.51% | 100.00% |
| PASSPORT | 383 | 96.19% | 86.18% | 96.19% | 96.83% | 95.56% |
| PASSWORD | 140 | 94.41% | 0.00% | 94.41% | 92.47% | 96.43% |
| PAYMENT_CARD | 229 | 94.44% | 31.16% | 93.84% | 91.32% | 96.51% |
| PERSON | 1,414 | 93.94% | 0.00% | 93.94% | 93.55% | 94.34% |
| PHONE | 865 | 97.27% | 0.00% | 97.39% | 97.90% | 96.88% |
| PIN | 150 | 90.91% | 54.37% | 90.91% | 85.80% | 96.67% |
| POSTAL_CODE | 267 | 91.19% | 18.79% | 91.03% | 84.35% | 98.88% |
| PRAN | 112 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| PRIVATE_KEY | 112 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| RATION_CARD | 112 | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% |
| STUDENT_ID | 112 | 97.82% | 66.27% | 97.39% | 94.92% | 100.00% |
| SWIFT_BIC | 179 | 95.65% | 0.00% | 95.91% | 93.62% | 98.32% |
| TAN | 112 | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% |
| UAN | 112 | 99.56% | 85.71% | 99.56% | 99.12% | 100.00% |
| UPI_ID | 341 | 99.71% | 90.73% | 99.71% | 99.42% | 100.00% |
| USERNAME | 168 | 96.49% | 0.00% | 96.49% | 94.83% | 98.21% |
| VEHICLE_REG | 398 | 82.44% | 0.00% | 82.44% | 81.73% | 83.17% |
| VOTER_ID | 112 | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% |

Group scores pool the spans in that group. The zxx group contains language-neutral text. Language and source are correlated. Hindi and mixed-script examples are synthetic. A small or repetitive benchmark may overstate generalization.

## Reproduction

With CLD installed and local data in place, run from the repository root using the original Phase 7.1 ZIP.

```powershell
python benchmarks/evaluate.py "$HOME/Downloads/cld_epoch_3.zip"
python benchmarks/report.py
```

The evaluator checks the Phase 7.1 ZIP against the Phase 8 comparison and the test bytes against the earlier audits. It runs the model once, supplies empty model predictions to the same rule engine for rules alone, and applies the engine to the original predictions for the hybrid. No model or rule parameters are fitted.

See [aggregate metrics, versions and checksums](results.json). Future changes based on these results require a fresh holdout for independent evaluation.
