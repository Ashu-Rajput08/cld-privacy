# Changelog

## 0.1.0 ·- 2026-12-27

First experimental Python distribution.

- Added local MiniLM detection for 40 types of sensitive information, a standalone rules mode and a hybrid mode.
- Added first-use Hugging Face download with file verification and cache-only operation. Local checkpoint ZIPs and folders remain supported.
- Added Unicode character offsets, reusable placeholders within each request and overlapping inference windows for longer inputs.
- Published [benchmark methodology and aggregate results](benchmarks/README.md) in the repository. The model can miss sensitive values and mistake ordinary quantities for OTPs.

The existing `PrivacyFilter` entry point remains email-only. Use `load_filter()` for the model.
