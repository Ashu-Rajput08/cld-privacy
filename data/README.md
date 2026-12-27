# Data and labels

Start with [eight fictional examples](samples/examples.json). They cover English, Hindi, Hinglish and mixed script. They are small rule regression fixtures and carry no benchmark claims.

| Directory or file | Use |
| --- | --- |
| [samples](samples) | Editable positive and negative examples |
| [label_map.csv](label_map.csv) | Forty CLD labels, external aliases and review notes |
| [templates](templates) | Original multilingual phrases, validation fields and test dialogue patterns |
| [maskara_languages.csv](maskara_languages.csv) | Reviewed, normalized context patterns and language tags |
| [audits](audits) | Historical counts, split checksums and source revisions |

## Add an example

```json
{
  "language": "en",
  "text": "Email mira@example.org for a copy.",
  "entities": [{"start": 6, "end": 22, "label": "EMAIL"}]
}
```

For every entity, `text[start:end]` must return the intended value without surrounding whitespace. Use zero-based Python character offsets, sorted non-overlapping spans, and an empty list for negative examples. Run `python -m unittest discover -s tests -p test_examples.py` from the project root. Keep the public fixtures limited to behavior supported by the rule engine. Use fictional data only.

## Full datasets

The repository excludes downloaded records and generated training, validation and test files. To reproduce the research, follow the [training guide](../training/README.md) and [build instructions](../docs/DEVELOPMENT.md). Each `@` field in a phrase template represents one labeled value. Keep related examples in the same split. Read the [source review](../docs/history/sources.md) before changing a mapping. Preserve the original [held-out measurements](../benchmarks/README.md).

## Source notices

These are dataset card declarations. Preserve provenance and review release terms before distributing derived data. Do not assign one blanket license to all rows.

- [Maskara, Somu Kandula](https://huggingface.co/datasets/somukandula/maskara-indian-pii-200k) declares [MIT](https://opensource.org/license/mit). Retain copyright and permission notices. Verify exact upstream notices before republishing.
- [NVIDIA Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) declares [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit NVIDIA, link the source and license, and identify modifications.
- [Gretel synthetic financial PII](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual) declares [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). Retain notices, include the license, and mark modified files. The card also mentions non-harmful use. Review this wording before redistribution.
- [OpenPII](https://huggingface.co/datasets/ai4privacy/pii-masking-openpii-1m) lists metadata category other and explicitly names [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit Ai4Privacy / Ai Suisse SA, copyright 2026 Ai Suisse SA, link the repository and license, and describe modifications.
