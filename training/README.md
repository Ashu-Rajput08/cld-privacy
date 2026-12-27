# Training and data preparation

Run scripts from the repository root. The runtime library and its examples do not depend on these scripts. Start with the [environment and reproduction instructions](../docs/DEVELOPMENT.md). Use a separate checkout for research because the generators write local data and derived reports.

| Step | Entry points | Purpose |
| --- | --- | --- |
| 1 | [fetch_sources.py](fetch_sources.py) | Retrieve source training data with revision checks |
| 2 | [generate_synthetic.py](generate_synthetic.py), [synthetic.py](synthetic.py) | Generate the pilot and larger multilingual synthetic component |
| 3 | [prepare_dataset.py](prepare_dataset.py), [audit_dataset.py](audit_dataset.py) | Map annotations, reserve disjoint splits and check token alignment |
| 4 | [augment_contrasts.py](augment_contrasts.py), [augment_context.py](augment_context.py) | Expand training examples and recalculate weights, preserving the holdouts |
| 5 | [package_training.py](package_training.py) | Build the matching notebook with `--phase71` after the dataset archive is ready |
| 6 | [train.py](train.py), [balance.py](balance.py) | Fine-tune on the GPU, rank checkpoints by validation macro F1 and measure the selected model on a separate challenge |

The [current Colab notebook](../notebooks/training.ipynb) embeds the training code. It checks the archive checksum before training. When you edit training code or data, regenerate the notebook and review the resulting diff. Archived notebooks document previous experiments.

Phase numbers in archive names, audit keys and hashes identify historical datasets. See [the research history](../docs/history/README.md). Keep raw data, processed examples, checkpoint files and notebook outputs out of Git.
