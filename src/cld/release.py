"""Asset manifest for the exact Phase 7.1 model evaluated in Phase 9."""
import hashlib
import os
from pathlib import Path

DEFAULT_REPO_ID = "ashuraj08/cld-privacy"

FILES = {
    "config.json": "05caa471b3ec6ffeeb68d2cc83806dbeb99d506e9df770bea384d1101046d3f7",
    "model.safetensors": "19680ca647e4928ff4f4f6551fa4c155e5a1810c7982a67995027e9306ae0f94",
    "tokenizer.json": "b74659c780d49afad7a7b9799868f75cbd3014fb6c34956e85a793028d38094a",
    "special_tokens_map.json": "06e405a36dfe4b9604f484f6a1e619af1a7f7d09e34a8555eb0b77b66318067f",
    "tokenizer_config.json": "b2e0abfa1251ec878d056016f830bd2261869408e7e05f1a9de6df1d1f02e385",
    "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
}


def verify_checkpoint(directory):
    for name, expected in FILES.items():
        with (Path(directory) / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"File does not match the tested Phase 7.1 release: {name}")


def _verified_snapshot(snapshot):
    root = Path(snapshot)
    for directory in (root, root / "phase71"):
        if all((directory / name).is_file() for name in FILES):
            verify_checkpoint(directory)
            return directory
    raise FileNotFoundError("No complete Phase 7.1 checkpoint at the repository root or in phase71/")


def download_checkpoint(repo_id, revision, local_files_only):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    repo_id = repo_id or os.environ.get("CLD_MODEL_REPO") or DEFAULT_REPO_ID
    if not repo_id:
        raise RuntimeError("Set CLD_MODEL_REPO to the Phase 7.1 Hugging Face owner/repository "
                           "or pass a local model path to load_filter().")
    options = dict(repo_id=repo_id, revision=revision,
                   allow_patterns=list(FILES) + [f"phase71/{name}" for name in FILES])
    try:
        return _verified_snapshot(snapshot_download(**options, local_files_only=True))
    except (LocalEntryNotFoundError, FileNotFoundError) as exc:
        if local_files_only:
            raise FileNotFoundError(f"No complete cached CLD checkpoint for {repo_id}") from exc
    return _verified_snapshot(snapshot_download(**options, local_files_only=False))
