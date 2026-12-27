"""Training-only entity balancing for MiniLM token classification."""
from collections import Counter


def assign_weights(rows):
    counts = Counter(s["label"] for r in rows for s in r["entities"])
    target = sum(counts.values()) / len(counts)
    for row in rows:
        if row["split"] != "train":
            raise ValueError("Training examples required")
        for span in row["entities"]:
            span["loss_weight"] = target / counts[span["label"]]


def bio_targets(row, offsets, entity_scale):
    """Return BIO strings (None for ignored tokens) and aligned loss weights."""
    tags = ["O" if a < b else None for a, b in offsets]
    weights = [float(tag is not None) for tag in tags]
    for span in row["entities"]:
        hits = [i for i, (a, b) in enumerate(offsets)
                if a < b and a < span["end"] and b > span["start"]]
        if not hits or any(tags[i] != "O" for i in hits):
            raise ValueError("Missing or shared entity tokens")
        for j, i in enumerate(hits):
            tags[i] = ("I-" if j else "B-") + span["label"]
            weights[i] = (entity_scale * span["loss_weight"] / len(hits)
                          if row["split"] == "train" else 1.0)
    return tags, weights


def weighted_loss(logits, labels, weights):
    """Use -100 for ignored labels. Normalize by token count for uniform sampling."""
    from torch.nn.functional import cross_entropy
    losses = cross_entropy(logits.float().flatten(0, 1), labels.flatten(),
                           ignore_index=-100, reduction="none")
    return (losses * weights.flatten()).sum() / labels.ne(-100).sum().clamp_min(1)
