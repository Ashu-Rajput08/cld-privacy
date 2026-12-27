---
language:
  - en
  - hi
library_name: transformers
pipeline_tag: token-classification
base_model: microsoft/Multilingual-MiniLM-L12-H384
datasets:
  - somukandula/maskara-indian-pii-200k
  - nvidia/Nemotron-PII
  - gretelai/synthetic_pii_finance_multilingual
  - ai4privacy/pii-masking-openpii-1m
tags:
  - pii
  - redaction
  - hinglish
  - minilm
  - named-entity-recognition
metrics:
  - f1
  - precision
  - recall
---
# CLD Privacy · Multilingual MiniLM for sensitive text

**Checkpoint** · Phase 7.1, epoch 3 · **Maintainer** · [ashuraj08](https://huggingface.co/ashuraj08)   [Ashu-Rajput08](https://github.com/Ashu-Rajput08)

CLD labels sensitive spans in English, Hindi, Romanized Hindi and Hindi-English mixed text. The checkpoint predicts 40 entity types through 81 BIO tags, including the outside tag. Categories cover contact information, Indian identifiers, health records, financial details, network addresses and credentials. The [configuration](https://huggingface.co/ashuraj08/cld-privacy/blob/main/phase71/config.json) lists each tag.

## Intended use

Use this experimental model to suggest redactions for human review or to measure detection performance. The model runs locally after download. Applications control where the original input and results go. Do not rely on this model as the sole control for confidential data, access decisions, regulatory compliance, or preventing disclosure to an external service.

## Load the checkpoint

Files are inside `phase71/`. The following example uses Transformers 4.57.1, PyTorch and SentencePiece. It displays labels and offsets without printing source values. Use short, fictional inputs.

```python
import torch
from transformers import BertForTokenClassification, XLMRobertaTokenizerFast

repo = "ashuraj08/cld-privacy"
options = dict(subfolder="phase71", revision="d7adc742fc834833db4926837eda65a6a46ae0e5")
tokenizer = XLMRobertaTokenizerFast.from_pretrained(repo, **options)
model = BertForTokenClassification.from_pretrained(repo, use_safetensors=True, **options).eval()
batch = tokenizer("मेरा email mira@example.org है।", return_offsets_mapping=True, return_tensors="pt")
offsets = batch.pop("offset_mapping")[0].tolist()
with torch.inference_mode():
    tags = model(**batch).logits.argmax(-1)[0].tolist()
for (start, end), tag in zip(offsets, tags):
    if end > start and tag:
        print(model.config.id2label[tag], start, end)
```

These are subtoken predictions. The CLD Python library groups BIO tags into spans, trims whitespace, and processes longer texts with overlapping windows of 128 tokens and a stride of 32. The package's optional regex and checksum rules are separate from the weights.

## Training

The encoder is [Microsoft Multilingual MiniLM](https://huggingface.co/microsoft/Multilingual-MiniLM-L12-H384) at revision `6e8c1ec6b4ec4e3fc6eb7d2cd834fcd582b61daf`. This BERT architecture has 12 layers, hidden size 384 and about 117.5 million parameters including the new classification head. All layers were fine-tuned on a Tesla T4.

| Training source | Rows | Preparation |
| --- | ---: | --- |
| CLD synthetic | 26,400 | Multilingual templates, contrasting identifiers, ordinary references and negative examples |
| [Maskara · Somu Kandula](https://huggingface.co/datasets/somukandula/maskara-indian-pii-200k) | 7,843 | Indian identifiers, language review and token field corrections |
| [Nemotron-PII · NVIDIA](https://huggingface.co/datasets/nvidia/Nemotron-PII) | 5,600 | Selected excerpts with mapped labels |
| [Gretel financial PII](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual) | 4,000 | English subset with mapped labels |
| [OpenPII · Ai4Privacy](https://huggingface.co/datasets/ai4privacy/pii-masking-openpii-1m) | 2,400 | English subset with mapped labels |

Training used 46,243 texts with 76,150 annotated spans. Cleaning included boundary checks, normalization, deduplication and grouping related examples across splits. Some categories rely entirely on generated examples. Synthetic identifiers may be masked or deliberately fail checksums.

Training used weighted cross-entropy with equal aggregate weight per entity type. Each span's weight was divided across its subtokens. Batch size was 32, maximum length 128, seed 42, and training lasted three epochs in FP16. AdamW used peak learning rates of 0.00003 for the encoder and 0.0003 for the head with 10% warmup and linear decay.

## Evaluation

The 5,000-row validation split selected epoch 3 by macro F1. A separate 320-row development challenge focused on four categories. The final held-out test contained 5,000 examples with 9,593 spans. Evaluation required an exact category and character-boundary match. These are standalone checkpoint results using CLD decoding.

| Split | Micro precision | Micro recall | Micro F1 | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Validation | 88.64% | 95.58% | 91.98% | 94.99% |
| Held-out test | 90.41% | 95.57% | 92.92% | 93.96% |

Of the test spans, 9,362 would have been fully covered, 151 partially visible and 80 completely visible. Redaction coverage measures whether all non-space characters would be hidden even if the label was wrong.

## Limitations and risks

- The model flagged 209 of 260 synthetic negative rows. Many ordinary counts and weights resembled one-time codes. Test OTP F1 was 45.75%.
- English, Hindi, Hinglish and mixed-script test micro F1 were 90.63%, 95.41%, 95.71% and 98.55%. Language groups differ in source and difficulty. All Hindi and mixed-script test rows were synthetic. Results cannot establish parity across dialects or communities.
- Repeated wording, incomplete annotations and synthetic identifiers limit representativeness. Review the model on fresh examples from the intended setting, including OCR errors, long text, typos and messages with no sensitive data.
- Avoid retaining raw inputs in logs or publishing examples containing real credentials or personal information.

## Attribution and terms

Microsoft's base model and Maskara each declare MIT. NVIDIA and Ai4Privacy / Ai Suisse SA (© 2026 Ai Suisse SA) declare [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Gretel declares [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) and includes a non-harmful-use statement. See the linked cards for source terms. The training pipeline filtered, excerpted, relabeled and combined the sources. The Python code license does not independently grant rights to these weights or the source datasets.

The SHA-256 digest of `phase71/model.safetensors` is `19680ca647e4928ff4f4f6551fa4c155e5a1810c7982a67995027e9306ae0f94`.
