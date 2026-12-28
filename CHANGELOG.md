# Changelog

## 0.1.1

### Added

- Added automated compatibility tests for Transformers and Hugging Face Hub.
- Added offline model loading, cache integrity and inference regression tests.
- Added `cld.__version__` for runtime package version inspection.
- Expanded the GitHub Actions test matrix to Python 3.11, 3.12 and 3.13.

### Changed

- Migrated inference to Transformers `>=5.4,<6`.
- Updated Hugging Face Hub support to `>=1.5,<3`.
- Updated tokenizer loading to use `XLMRobertaTokenizer`.
- Removed direct dependency pins on Tokenizers, SentencePiece and Protobuf.
- Updated installation documentation and dependency compatibility information.

### Fixed

- Fixed duplicate entity detections caused by overlapping tokenizer character offsets.

### Compatibility

- Transformers 4 and Hugging Face Hub 0.x are no longer supported.
- Projects requiring older dependency versions should use a separate environment.
- The Phase 7.1 model weights, architecture and 40 detection categories remain unchanged.

## 0.1.0 · 2026-12-27

First experimental Python distribution.

- Added local MiniLM detection for 40 types of sensitive information, a standalone rules mode and a hybrid mode.
- Added first-use Hugging Face download with file verification and cache-only operation. Local checkpoint ZIPs and folders remain supported.
- Added Unicode character offsets, reusable placeholders within each request and overlapping inference windows for longer inputs.
- Published [benchmark methodology and aggregate results](benchmarks/README.md) in the repository. The model can miss sensitive values and mistake ordinary quantities for OTPs.

The existing `PrivacyFilter` entry point remains email-only. Use `load_filter()` for the model.
