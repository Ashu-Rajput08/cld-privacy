# CLD roadmap

The current release candidate supports local text redaction across 40 entity types. The next priority is reducing unnecessary redactions without exposing more sensitive values. The items below are proposals. See [how to contribute](CONTRIBUTING.md) before implementing a change.

## Good first issues

| Task | What to contribute | How to verify |
| --- | --- | --- |
| Add multilingual fixtures | A pair of fictional positive and negative sentences in each language style you know | Check Python character offsets and explain the expected finding |
| Improve the offline example | Show a helpful response to an empty cache without printing user text | Demonstrate it with networking disabled |
| Document ambiguous fields | Explain when a code represents a banking PIN, postal code or ordinary reference | Include invented examples and the expected label for each |

## Detection quality

- **OTP false alarms.** Collect independent examples of ordinary amounts, measurements, times and counts alongside invented authentication messages. Report false alarms and OTP recall together. Avoid special-casing benchmark phrases.
- **Address boundaries.** Test units, multi-line addresses and postal codes. Count partially exposed addresses as well as exact matches.
- **Language coverage.** Seek native-speaker review for Hindi and Roman Hindi, and document regional variation. Evaluate new languages independently before advertising support.
- **Long text.** Test entities crossing window boundaries. Include cases with emoji, combining characters, whitespace and repeated identifiers.

## Engineering proposals

- Measure CPU latency, peak memory and download size before considering quantization. Check results against the same fixtures and an independent evaluation set.
- Explore integration examples that inspect what an application sends to a mock client. Never send sensitive text to a live service during tests.
- Propose new categories in an issue first. Changing the label set affects the model head, training data, configuration and evaluation.

## Release criteria

Keep original [benchmark results](benchmarks/README.md) available. For proposed model or policy changes, provide a reproducible comparison on fresh data, disclose trade-offs and document migration requirements. Packaging changes should install from a built wheel in a new environment.
