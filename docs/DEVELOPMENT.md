# Development and reproducibility

## Work on the library

Use a fresh checkout and Python 3.11 or later. The documented release checks used Windows and Python 3.13. From the repository root on PowerShell run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On Linux or macOS use `.venv/bin/python` instead. The test suite uses fictional inputs and mocked downloads. Integration checks skip when private generated files are absent. You can run the public examples without running training or downloading any training datasets.

| Path | Purpose |
| --- | --- |
| [src/cld](../src/cld) | Public loader, redaction, MiniLM inference, model checksums and hybrid rules |
| [tests](../tests) | Offline unit tests and conditional local dataset checks |
| [training](../training) | Data generation, audits and model training |
| [benchmarks](../benchmarks) | Development comparisons, held-out measurements and scoring scripts |
| [tools](../tools) | Installed package verification and model staging |
| [examples](../examples) | Scripts for each public mode and offline inference |
| [notebooks](../notebooks) | Colab environment checks and training entry points |
| [data](../data) | Source notes, synthetic templates, label mappings and aggregate results |

## Rebuild data and training inputs

These steps are optional. Use a disposable checkout because the builders replace generated files and some tracked audits. Review [dataset terms](../THIRD_PARTY_NOTICES.md) first. Rebuilding requires network access, disk space and matching upstream revisions. The OpenPII fetch checks the revision served by the dataset viewer and stops if it has changed. Do not silently replace a revision.

Activate the virtual environment. For compatibility with the recorded preparation environment use Python 3.13 and the versions in [Phase 5](history/phase5.md). The following commands run from the root.

```powershell
python -m pip install pyarrow==22.0.0
python -c "from huggingface_hub import snapshot_download; snapshot_download('microsoft/Multilingual-MiniLM-L12-H384', revision='6e8c1ec6b4ec4e3fc6eb7d2cd834fcd582b61daf', allow_patterns=['config.json','special_tokens_map.json','sentencepiece.bpe.model','tokenizer_config.json'], local_dir='.cache/minilm')"
python training/fetch_sources.py
python training/prepare_dataset.py
python training/audit_dataset.py
python training/augment_contrasts.py
python training/augment_context.py
python training/package_training.py --phase71
```

The scripts combine synthetic fixtures and four external training sources. Phase 7 and 7.1 modify only the training copy. Check [Phase 7](history/phase7.md) and [Phase 7.1](history/phase71.md) for design decisions. Compare generated hashes to the committed audits before interpreting results. Regenerating Phase 7.1 with changed challenge data requires a new baseline. Prior checkpoints and generated archives are excluded from Git.

For an optional retraining run, open [training.ipynb](../notebooks/training.ipynb) in a fresh Colab T4 runtime and select the matching `data/processed/cld_phase71.zip`. Only upload data you are authorized to process there. Drive mounting defaults to off. Download the selected ZIP and final `metrics.json` before disconnecting. Training starts from the original Microsoft encoder. Different hardware or dependencies can change the results.

## Evaluation boundaries

For a quick look at the saved metrics without retraining or loading test records, open [the evaluation notebook](../notebooks/evaluation.ipynb). Run it in a local notebook environment from the checkout or its notebooks directory.

The [Phase 8 comparison](history/phase8.md) is a development measurement. The [Phase 9 report](../benchmarks/README.md) records the first held-out evaluation. The archival evaluator checks the exact SHA-256 of the original Colab ZIP. Repacking the six public inference files does not reproduce that ZIP. The original also included a validation report. Verify the public model separately with [the release manifest](../src/cld/release.py).

Keep historical reports unchanged. For future models, use independent samples and separate output paths. Record the checkpoint digest, code version, corpus provenance, language, sample count and false alarms alongside precision, recall and F1.
