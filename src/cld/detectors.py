"""Public selection of the three systems evaluated in Phase 9."""
from pathlib import Path
from typing import Literal

from .hybrid import HybridFilter, combine
from .privacy import Finding, PrivacyFilter


class ModelFilter(PrivacyFilter):
    """Use the 40-category MiniLM classifier without supplemental rules."""

    def __init__(self, checkpoint: str | Path, device: str = "cpu"):
        from .minilm import MiniLM
        self.model = MiniLM(checkpoint, device)

    def detect(self, text: str) -> tuple[Finding, ...]:
        if not isinstance(text, str):
            raise TypeError("Expected a string")
        return self.model.predict([text])[0]


class RulesFilter(PrivacyFilter):
    """Run the standalone format, checksum, and context rules offline."""

    def detect(self, text: str) -> tuple[Finding, ...]:
        if not isinstance(text, str):
            raise TypeError("Expected a string")
        return combine(text, ())


def load_filter(checkpoint: str | Path | None = None, *,
                mode: Literal["model", "rules", "hybrid"] = "model",
                device: str = "cpu", repo_id: str | None = None,
                revision: str | None = None, local_files_only: bool = False) -> PrivacyFilter:
    """Load the verified model on first use. Rules and local paths stay offline."""
    if mode not in ("model", "rules", "hybrid"):
        raise ValueError("Choose model, rules or hybrid")
    if mode == "rules":
        if checkpoint is not None or repo_id or revision:
            raise ValueError("Rules mode does not use a checkpoint")
        return RulesFilter()
    if checkpoint is not None and repo_id is not None:
        raise ValueError("Choose a local checkpoint or a Hugging Face repo_id")
    if revision and checkpoint is not None:
        raise ValueError("revision requires repo_id")
    if checkpoint is not None and not Path(checkpoint).exists():
        raise FileNotFoundError(f"CLD checkpoint not found: {checkpoint}")
    try:
        if checkpoint is None:
            from .release import download_checkpoint
            checkpoint = download_checkpoint(repo_id, revision, local_files_only)
        detector = ModelFilter if mode == "model" else HybridFilter
        return detector(checkpoint, device=device)
    except ModuleNotFoundError as exc:
        if exc.name not in ("torch", "transformers", "huggingface_hub", "sentencepiece"):
            raise
        raise ImportError("Missing model dependency. Run python -m pip install cld-privacy") from exc
