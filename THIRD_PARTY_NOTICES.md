# Third-party notices

This file records the sources used to develop the evaluated Phase 7.1 checkpoint. The project code license covers original CLD code. Model files, external datasets and dependencies retain their own terms. This source distribution excludes the downloaded datasets, derived training rows and model files.

| Source and credit | Declared terms | Use in CLD |
| --- | --- | --- |
| [Microsoft Multilingual MiniLM](https://huggingface.co/microsoft/Multilingual-MiniLM-L12-H384/tree/6e8c1ec6b4ec4e3fc6eb7d2cd834fcd582b61daf) | [MIT](https://opensource.org/license/mit) | Initialized the encoder and tokenizer. Added an 81-tag head and fine-tuned all layers. |
| [Maskara · Somu Kandula](https://huggingface.co/datasets/somukandula/maskara-indian-pii-200k/tree/0146bc560e657a52a17113b9fb227498b751901a) | [MIT](https://opensource.org/license/mit) | Selected and mapped spans, reviewed language patterns, corrected token labels and filtered ambiguous rows. |
| [Nemotron-PII · NVIDIA](https://huggingface.co/datasets/nvidia/Nemotron-PII/tree/b70ffaf5ff39e079776134c5bf4381f00a9fd1ed) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Selected excerpts and mapped source labels. |
| [Gretel synthetic financial PII](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual/tree/7b844d16738527a04264f50214cb426a4cea0897) | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) | Selected English excerpts and mapped source labels. The dataset card also references non-harmful use. |
| [OpenPII · Ai4Privacy](https://huggingface.co/datasets/ai4privacy/pii-masking-openpii-1m/tree/ecfdc547f4a0955600cfe6ab98ba2a162207fcc0) · © 2026 Ai Suisse SA | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) per the dataset card | Selected English excerpts, assembled name and address spans, and mapped labels. |

CLD normalized offsets, filtered and combined samples, excluded overlapping values and assigned local splits. See the [mapping](data/label_map.csv) and [audit](data/audits/phase5_audit.json). No endorsement by any upstream provider is implied.

Review original licenses, copyright notices, attribution requirements and any use conditions before redistributing upstream material or assigning terms to the separate checkpoint. This list records declarations rather than a legal determination about derivative weights.
