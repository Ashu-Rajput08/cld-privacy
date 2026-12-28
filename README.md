# CLD Privacy

[![PyPI version](https://img.shields.io/pypi/v/cld-privacy)](https://pypi.org/project/cld-privacy/)

[![Tests](https://github.com/Ashu-Rajput08/cld-privacy/actions/workflows/tests.yml/badge.svg)](https://github.com/Ashu-Rajput08/cld-privacy/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model-yellow)](https://huggingface.co/ashuraj08/cld-privacy)

Detect and redact sensitive information locally in English, Hindi, Hinglish and mixed-script text. CLD uses a fine-tuned multilingual MiniLM model with 40 categories. You can also run format and context rules on their own or combine them with the model.

[Model on Hugging Face](https://huggingface.co/ashuraj08/cld-privacy) · [Model card](MODEL_CARD.md) · [Test results](benchmarks/README.md) · [Examples](examples/README.md) · [Contribute](CONTRIBUTING.md) · [Roadmap](ROADMAP.md)

> **Experimental · 0.1.1**  
> Review redacted text before sharing it. The model can miss sensitive data and mistake ordinary numbers for one-time passwords. CLD processes only the text you give it. It cannot intercept network traffic, logs, or other application requests.

## Installation

CLD Privacy is available on [PyPI](https://pypi.org/project/cld-privacy/).

Requires Python 3.11 or later.

```bash
pip install cld-privacy
```

CLD 0.1.1 requires PyTorch `>=2.6`, Transformers `>=5.4,<6` and Hugging Face Hub `>=1.5,<3`. Let pip select a compatible pair. If another project requires Transformers 4 or Hub 0.x, install CLD in a separate environment. The Phase 7.1 model weights are unchanged.

## Quick start

## Quick start

```python
from cld import load_filter

detector = load_filter()

result = detector.protect("My OTP is 123456.")
print(result.text)
```

Output:

```text
My OTP is [OTP_1].
```

The model automatically downloads from Hugging Face on first use.
Subsequent calls reuse the locally cached model.

## How redaction works

```mermaid
flowchart LR
    T["Input text"] --> D{"Mode"}
    D -->|model| M["MiniLM"]
    D -->|rules| R["Formats and checksums"]
    D -->|hybrid| H["MiniLM and rules"]
    M --> S["Labeled character spans"]
    R --> S
    H --> S
    S --> A["detect returns findings"]
    S --> B["protect replaces values"]
```

## Choose a mode

| Call | How it works | Model download |
| --- | --- | --- |
| `load_filter()` | MiniLM alone, the default | First use |
| `load_filter(mode="rules")` | Patterns, checksums and nearby wording for selected categories | None |
| `load_filter(mode="hybrid")` | MiniLM with additional detections, conflict handling and suppression | First use, shared cache |

```python
from cld import load_filter

rules = load_filter(mode="rules")
text = "Email mira@example.org or use OTP 483921"
for item in rules.detect(text):
    print(item.label, item.start, item.end)
print(rules.protect(text).text)
# Email [EMAIL_1] or use OTP [OTP_1]
```

`detect` returns findings with a label and zero-based Python character offsets. The end is exclusive. `protect` returns a `Result` with redacted `text` and the original `findings`. Repeated values with the same label reuse their placeholder within a call. Placeholder numbering restarts on each call. Use `load_filter()` for full model coverage. The legacy `PrivacyFilter()` class handles email only.

### Offline use and troubleshooting

- After the first download, use `load_filter(local_files_only=True)` to require cached files. A missing or incomplete cache raises an error.
- For an offline machine, copy the six files in [phase71](https://huggingface.co/ashuraj08/cld-privacy/tree/main/phase71) into one directory, then call `load_filter("path/to/phase71")`. Trusted CLD checkpoint ZIPs are also supported. Direct local paths bypass the Hub hash check.
- For a checksum mismatch, check the [release manifest](src/cld/release.py) and obtain a verified copy. Avoid disabling verification. The optional `repo_id` and `CLD_MODEL_REPO` overrides are for mirrors of the same release.
- If inference or downloading fails, handle the error before forwarding text. Sending the original message as a fallback can expose it.

## Supported categories

| Group | Labels |
| --- | --- |
| Personal and contact | PERSON, EMAIL, PHONE, ADDRESS, POSTAL_CODE, DOB, USERNAME |
| Accounts and credentials | PASSWORD, OTP, API_KEY, ACCESS_TOKEN, JWT, PRIVATE_KEY |
| Banking and payment | PAYMENT_CARD, BANK_ACCOUNT, IBAN, SWIFT_BIC, CVV, PIN, CARD_EXPIRY, UPI_ID, IFSC |
| Network | IP_ADDRESS, MAC_ADDRESS |
| Documents and work | PASSPORT, DRIVING_LICENSE, NATIONAL_ID, VEHICLE_REG, EMPLOYEE_ID, STUDENT_ID |
| India-specific records | AADHAAR, PAN, VOTER_ID, GSTIN, UAN, PRAN, RATION_CARD, TAN |
| Health | ABHA, MEDICAL_RECORD_ID |

## What the benchmark measured

The held-out split contained 5,000 texts and 9,593 labeled spans. A match requires both the correct category and exact character boundaries. Macro F1 weights the 40 categories equally. Micro F1 pools all entity predictions.

| System | Precision | Recall | Micro F1 | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| MiniLM | 90.41% | 95.57% | 92.92% | 93.96% |
| Rules | 98.01% | 31.36% | 47.51% | 45.93% |
| MiniLM + rules | 90.38% | 95.60% | 92.92% | 93.90% |

**Redaction gaps matter.** MiniLM left 151 values partly visible and 80 entirely visible. Both model-based modes flagged 209 of 260 synthetic negative rows. Errors clustered around ordinary quantities such as ingredient weights and crowd counts. Hindi and mixed-script test examples were synthetic. Real-world performance may differ substantially.

Explore the saved scores in the [evaluation notebook](notebooks/evaluation.ipynb). See the [category and language breakdown](benchmarks/README.md), [machine-readable results](benchmarks/results.json) and [reproduction guide](docs/DEVELOPMENT.md). The held-out set is now a historical benchmark. Use fresh data for independent claims after making changes based on it.

## Get involved

Try `python examples/basic_usage.py` after installing from a checkout. It runs without a checkpoint. To make a first contribution, add one fictional example and a contrasting negative to the [sample file](data/samples/examples.json). Follow the [fixture instructions](data/README.md) and the [contributor guide](CONTRIBUTING.md). See the [roadmap](ROADMAP.md) for larger proposals.

## Project guide

- [Contributing and starter tasks](CONTRIBUTING.md) · [Community standards](CODE_OF_CONDUCT.md) · [Security reporting](SECURITY.md)
- [Data and samples](data/README.md) · [Training](training/README.md) · [Research history](docs/history/README.md)  · [Changelog](CHANGELOG.md)
- [Code license](LICENSE) · [Model and dataset notices](THIRD_PARTY_NOTICES.md)

The repository contains the Python library, training and evaluation tools, notebooks, synthetic templates and aggregate reports. Model weights and raw or processed training records are distributed separately or regenerated locally.
