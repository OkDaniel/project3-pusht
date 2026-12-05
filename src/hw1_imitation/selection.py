"""The approved validation-only checkpoint comparison and file hashes."""

import hashlib
import math
from pathlib import Path

SELECTION_RULE = "highest validation mean episode-maximum reward; then lowest imitation loss; then earliest step"


def is_better_checkpoint(candidate: dict, incumbent: dict | None) -> bool:
    """Exact ties retain the earlier update. No tolerance or success-rate tie-breaker."""
    def key(record):
        score, loss = record["score_mean"], record["validation_loss"]
        if not math.isfinite(score) or not math.isfinite(loss):
            raise ValueError("Checkpoint selection requires finite validation measurements.")
        return (score, -loss, -record["step"])
    candidate_key = key(candidate)
    return incumbent is None or candidate_key > key(incumbent)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
