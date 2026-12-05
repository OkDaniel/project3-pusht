"""Frozen-selected-only final protocol. No training or validation seed guard is relaxed."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

import numpy as np
from torch import nn

from hw1_imitation.evaluation import make_env, resize_frame
from hw1_imitation.protocol import load_normalizer
from hw1_imitation.rollouts import _evaluate_policy_core
from hw1_imitation.selection import is_better_checkpoint, sha256_file
from hw1_imitation.train import load_checkpoint

TEST_SEEDS = tuple(range(1000, 1030))
POLICY_SEED_BASE = 42
EXPECTED_STEPS = {"mse": 14000, "flow": 16000}
MANIFEST_PATH = Path("frozen_models/manifest.json")
FINAL_DIR = Path("artifacts/final_evaluation")


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json_new(path: Path, value: dict) -> None:
    """Atomically create a JSON record and refuse to overwrite an existing one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(value, file, indent=2, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.link(temporary, path)  # Atomic, and raises if path already exists.
    finally:
        temporary.unlink(missing_ok=True)


def verify_frozen_pair():
    """Load exactly the two frozen selected files and verify the pre-test contract."""
    manifest = read_json(MANIFEST_PATH)
    assert manifest["final_matched_training_budget"] == 20000
    assert manifest["extension_triggered"] is False
    assert manifest["validation_reset_seeds"] == list(range(50))
    normalizer_path = Path("frozen_models/normalizer.npz")
    assert manifest["normalizer_path"] == str(normalizer_path)
    assert sha256_file(normalizer_path) == manifest["normalizer_sha256"]
    assert normalizer_path.stat().st_mode & 0o222 == 0
    normalizer = load_normalizer(normalizer_path)
    policies, checked = {}, {}
    shared_split = None
    for policy, expected_step in EXPECTED_STEPS.items():
        entry = manifest["models"][policy]
        path = Path(f"frozen_models/{policy}/selected.pt")
        assert entry["checkpoint_path"] == str(path)
        assert entry["selected_step"] == expected_step
        assert sha256_file(path) == entry["checkpoint_sha256"]
        assert path.stat().st_mode & 0o222 == 0
        model, embedded_normalizer, checkpoint = load_checkpoint(path)
        assert checkpoint["step"] == expected_step
        config = json.loads(json.dumps(checkpoint["config"]))
        assert config == entry["configuration"] == read_json(f"frozen_models/{policy}/config.json")
        assert config == read_json(f"exp/full_20000_{policy}/config.json")
        expected = {"policy_type": policy, "num_steps": 20000, "hidden_dims": [128, 128, 128],
                    "batch_size": 128, "lr": 0.0003, "seed": 42, "split_seed": 42,
                    "chunk_size": 8, "flow_num_steps": 10, "num_threads": 1,
                    "policy_seed": 42, "validation_noise_seed": 1729,
                    "log_interval": 500, "eval_interval": 2000, "eval_seeds": list(range(50))}
        assert all(config[key] == value for key, value in expected.items())
        split = read_json(f"frozen_models/{policy}/split.json")
        assert split == entry["split"] == read_json(f"exp/full_20000_{policy}/split.json")
        if shared_split is not None:
            assert split == shared_split
        shared_split = split
        index = read_json(f"exp/full_20000_{policy}/checkpoint_index.json")
        winner = None
        for candidate in index["evaluated"]:
            assert candidate["validation_reset_seeds"] == list(range(50))
            if is_better_checkpoint(candidate, winner):
                winner = candidate
        assert winner["step"] == expected_step
        assert winner["checkpoint_sha256"] == entry["checkpoint_sha256"]
        assert checkpoint["evaluation"]["score_mean"] == entry["score_mean"] == winner["score_mean"]
        assert checkpoint["validation_loss"] == entry["validation_loss"] == winner["validation_loss"]
        selection = read_json(f"exp/full_20000_{policy}/selected.json")
        assert selection["selected_checkpoint_sha256"] == entry["checkpoint_sha256"]
        assert sha256_file(Path(entry["source_evaluated_checkpoint_path"])) == entry["checkpoint_sha256"]
        for key in ("state_mean", "state_std", "action_mean", "action_std"):
            np.testing.assert_array_equal(getattr(normalizer, key), getattr(embedded_normalizer, key))
        linear = [layer for layer in model.net if isinstance(layer, nn.Linear)]
        assert linear[0].in_features == (5 if policy == "mse" else 22)
        assert [layer.out_features for layer in linear] == [128, 128, 128, 16]
        assert sum(isinstance(layer, nn.ReLU) for layer in model.net) == 3
        assert (model.state_dim, model.action_dim, model.chunk_size) == (5, 2, 8)
        assert sum(p.numel() for p in model.parameters()) == entry["parameter_count"]
        model.eval()
        policies[policy] = model
        checked[policy] = {"checkpoint_path": str(path), "checkpoint_sha256": sha256_file(path),
                           "selected_step": expected_step, "configuration": config, "split": split,
                           "architecture_and_inference_verified": True,
                           "validation_selection_verified": True}
    return policies, normalizer, {
        "frozen_manifest_sha256": sha256_file(MANIFEST_PATH),
        "normalizer_path": str(normalizer_path), "normalizer_sha256": sha256_file(normalizer_path),
        "models": checked, "only_frozen_selected_checkpoints_loaded": True,
    }


def source_fingerprint() -> dict:
    paths = [Path("scripts/run_final_evaluation.py"), Path("scripts/preflight_final_evaluation.py"),
             Path("src/hw1_imitation/final_evaluation.py"), Path("src/hw1_imitation/rollouts.py"),
             Path("src/hw1_imitation/evaluation.py"), Path("src/hw1_imitation/model.py"),
             Path("src/hw1_imitation/protocol.py")]
    return {str(path): sha256_file(path) for path in paths}


def final_episode(model, normalizer, *, reset_seed: int) -> dict:
    """One prescribed seed through the shared core; no rendering in numerical testing."""
    if reset_seed not in TEST_SEEDS:
        raise ValueError("Final numerical evaluation accepts prescribed seeds 1000-1029 only.")
    return _evaluate_policy_core(
        model, normalizer, seeds=(reset_seed,), policy_seed=POLICY_SEED_BASE, flow_num_steps=10,
        env_factory=make_env, frame_resize=resize_frame)


def summarize_episodes(records: list[dict]) -> dict:
    episodes = [record["episode"] for record in records]
    rewards = [episode["max_reward"] for episode in episodes]
    count = sum(bool(episode["success"]) for episode in episodes)
    return {"score_mean": float(np.mean(rewards)), "score_std": float(np.std(rewards, ddof=0)),
            "std_convention": "population (ddof=0)", "success_count": count,
            "success_rate": count / len(episodes), "episode_count": len(episodes),
            "mean_episode_runtime_seconds": float(np.mean([e["runtime_seconds"] for e in episodes])),
            "total_unrecorded_evaluation_runtime_seconds": sum(r["evaluation_runtime_seconds"] for r in records),
            "mean_episode_length": float(np.mean([episode["length"] for episode in episodes])),
            "policy_seed_base": POLICY_SEED_BASE, "flow_num_steps": 10, "chunk_size": 8,
            "routine_rendering": False, "episodes": episodes}
