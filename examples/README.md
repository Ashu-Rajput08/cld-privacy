# Run the examples

From a checkout, install the library with `python -m pip install .` in a virtual environment. Run each command from the repository root. Use only fictional text and review the output for missed values.

| Command | What it demonstrates |
| --- | --- |
| `python examples/basic_usage.py` | No checkpoint needed. Print placeholders and exclusive-end offsets. |
| `python examples/multilingual.py` | Load MiniLM once and redact four language styles. The first run downloads about 492 MB. |
| `python examples/hybrid_detection.py` | Apply rules alongside MiniLM with the same cached files. |
| `python examples/offline_usage.py` | Require a complete local cache. An empty cache raises an error. |
| `python examples/offline_usage.py path/to/phase71` | Use a trusted local folder containing the six inference files. |

The first script prints

```text
Send a copy to [EMAIL_1]. OTP: [OTP_1]
EMAIL 15 31
OTP 38 44
```

The [fictional fixtures](../data/samples/examples.json) show expected annotations. A contributor can run `python -m unittest discover -s tests -p test_examples.py` without loading the checkpoint.
