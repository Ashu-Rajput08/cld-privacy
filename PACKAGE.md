# CLD Privacy

Experimental local detection and redaction for English, Hindi, Hinglish and mixed-script text. Requires Python 3.11 or later. The original package code uses the MIT license. See the [model repository](https://huggingface.co/ashuraj08/cld-privacy) for model information and source credits.

## Install

```shell
pip install cld-privacy
```

CLD 0.1.1 requires PyTorch `>=2.6`, Transformers `>=5.4,<6` and Hugging Face Hub `>=1.5,<3`. Let pip select a compatible pair. If another project requires Transformers 4 or Hub 0.x, install CLD in a separate environment. The Phase 7.1 model weights are unchanged.

This installs the library and model dependencies, including PyTorch. The first call to `load_filter()` downloads about 492 MB from [ashuraj08/cld-privacy](https://huggingface.co/ashuraj08/cld-privacy) and verifies the six files against the tested Phase 7.1 release. Later calls reuse the Hugging Face cache. Model files are separate from the wheel.

## Try the rules

Rules mode skips the checkpoint download.

```python
from cld import load_filter

detector = load_filter(mode="rules")
print(detector.protect("Email mira@example.org or use OTP 483921").text)
# Email [EMAIL_1] or use OTP [OTP_1]
```

## Use MiniLM

```python
from cld import load_filter

detector = load_filter()
result = detector.protect("मेरा email mira@example.org है।")
print(result.text)
for finding in result.findings:
    print(finding.label, finding.start, finding.end)
```

Load the detector once and reuse it. The default uses the fine-tuned model alone. Pass `mode="hybrid"` to supplement it with rules. The original `PrivacyFilter()` remains email-only. Use `detect(text)` for findings without replacement. Offsets refer to the original Python string, with the end excluded.

Text processing runs locally. Use `load_filter(local_files_only=True)` to require cached files or `load_filter("cld_epoch_3.zip")` for a trusted local checkpoint. A directory is also supported. For a mirror of the same release, pass `repo_id` or set `CLD_MODEL_REPO`. A checksum mismatch stops loading.

## Limitations

Treat all outputs as potentially sensitive. The detector can leave personal information visible and can mistake ordinary numbers for one-time passwords. On the reserved benchmark, MiniLM alone scored 92.92% micro F1 and left 231 of 9,593 annotated values partially or entirely visible. It flagged 209 of 260 synthetic negative sentences. These figures do not predict performance on every input. Use fictional examples for testing and review redactions before sharing.
