# Research history

These notes describe how the benchmark developed. Their recommendations and counts refer to the stage shown. For current reproduction steps, see the [developer guide](../DEVELOPMENT.md).

| Stage | Record |
| --- | --- |
| Source selection and pilot | [Sample audit](sources.md) and [synthetic review](synthetic_audit.md) |
| Dataset preparation | [Data cleaning and split policy](phase5.md) |
| Baseline training | [First Colab run](../../notebooks/archive/baseline.ipynb) |
| Contrast examples | [Error analysis](phase7.md) and [retraining](../../notebooks/archive/contrasts.ipynb) |
| Current model | [Hard negatives and challenge set](phase71.md) |
| Hybrid policy | [Development comparison](phase8.md) |
| Held-out evaluation | [Original measurements](../../benchmarks/README.md) |

The evaluation source hashes in the published report describe the original run. Repository reorganization changed script paths. Do not replace the historical results when working on a new policy.
