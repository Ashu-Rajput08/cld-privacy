# Maintainer release checklist

## Before making the repository public

1. Confirm the license and copyright credit for original CLD code. Review [third-party notices](../THIRD_PARTY_NOTICES.md) separately. The code license does not settle licensing of model weights. Confirm those terms before adding a model license tag.
2. Review the diff and staged file list. Exclude raw or processed data, environment files, tokens, caches, model weights, distributions and notebook outputs. Use the source tree as the Git root.
3. Confirm the [security policy](../SECURITY.md), enable private vulnerability reporting under repository security settings, and provide a private contact route if the feature is unavailable.
4. The [pull request workflow](../.github/workflows/tests.yml) checks package builds and tests on Python 3.11 and 3.13. Confirm it passes on GitHub. Use the [contributor checks](../CONTRIBUTING.md) and review benchmark limitations. Confirm package name ownership, version and project URLs before publishing. Mark the changelog with the actual release date only when released.

## Hugging Face

Upload the contents of [MODEL_CARD.md](../MODEL_CARD.md) as `README.md` at the root of [ashuraj08/cld-privacy](https://huggingface.co/ashuraj08/cld-privacy/tree/main). Preserve the YAML header. Keep the six inference files under `phase71/`. Check that the rendered page includes the evaluation, limitations and source credits. Avoid committing personal data or training archives. Test the public example in a clean cache and verify a fresh process can load offline.

## Build the Python package

Run from a clean checkout. Use a separate environment for package testing. Run the following in an activated build environment.

```shell
python -m pip install build twine
python -m build
python -m twine check dist/*
```

Inspect wheel and source archive contents, including license and notices. In a clean test environment install the exact wheel, run `python -m pip check`, then run the README examples outside the checkout. The optional `tools/check_install.py` script exercises all modes using a trusted local ZIP or folder. Confirm the first-use download separately with `load_filter()`.

## Manual publication

- Push the reviewed source tree and tag the released commit. Never commit publishing credentials.
- Upload the reviewed wheel and source archive for the same version to PyPI using the maintainer account. Check the public project description and filenames.
- In another clean environment run `python -m pip install cld-privacy==0.1.0` for this release. Verify the imported version and run both online and offline examples. Use only fictional inputs for external testing. Record failures before inviting other testers.
