# Contributing to CLD

A short, fictional example that reproduces a failure is a useful contribution. If you can fix it too, include the regression test with the change.

## Start here

See [good first issues](ROADMAP.md#good-first-issues). A first pull request can be as small as a pair of [fictional samples](data/README.md#add-an-example). No GPU or training run is needed. For a new feature, explain the user problem and expected behavior in a feature request before making a large change.

| Area | Useful first contribution |
| --- | --- |
| OTP false alarms | Collect new ways to describe quantities, prices and counts. Pair each with a real OTP context using invented numbers. |
| Addresses | Check apartment numbers, street boundaries and postal codes in short and multi-line addresses. |
| Hindi and Hinglish | Review natural wording, transliteration, code switching and Unicode boundaries with native speakers. |
| Evaluation | Add independently authored negative and noisy examples with documented provenance. |
| Performance | Benchmark CPU time and memory on short messages and text crossing the 128-token window. Report hardware and versions. |

## Protect the people whose data you handle

Use fictional material only. Do not paste real names, contact details, account numbers, logs, tokens, private keys or medical records into issues, notebooks or patches. Avoid screenshots that reveal usernames, file paths or account details. For vulnerabilities use [private reporting](SECURITY.md).

## From checkout to pull request

1. Fork the repository, clone your fork and create a topic branch. Keep each pull request focused on one problem.
2. Use a virtual environment with Python 3.11 or later. From the project root run `python -m pip install -e .`.
3. Run `python -m unittest discover -s tests -v`. Data-dependent checks skip when their local inputs are absent. See [development notes](docs/DEVELOPMENT.md).
4. Reproduce the problem with a small test. Include both a sensitive example that must remain protected and a similar ordinary example. Assert labels and offsets as well as the output text.
5. Run the suite again, review `git diff` and `git status --short`, and remove generated data, credentials, environments, weights and notebook outputs from your proposed changes.
6. Open a pull request describing the user impact, the change, how you tested it and any remaining risks. Update public docs when behavior changes.

## Evaluation and data changes

Use half-open Python string offsets. Keep translations, duplicates and related templates together. Document the source, revision, permission to use it and transformations for every new corpus. Share generators or small original fixtures instead of downloaded datasets.

Keep [the original test report](benchmarks/README.md) intact. Avoid hardcoding benchmark sentences or selecting thresholds on the historical test. Evaluate new changes on a separate, previously unused sample and report its size, source, coverage and false positives. Distinguish model, rules and hybrid results. Report harm from partial redaction separately from type errors.

Submit only material you have the right to contribute. Contributions to the original project code are offered under the [project license](LICENSE). Follow the [code of conduct](CODE_OF_CONDUCT.md).
