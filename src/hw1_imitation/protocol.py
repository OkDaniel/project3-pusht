"""Episode split and train-only statistics around the unchanged Berkeley loader."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hw1_imitation.data import Normalizer, PushtChunkDataset, download_pusht, load_pusht_zarr

VALIDATION_SEEDS = tuple(range(50))
FINAL_TEST_SEEDS = tuple(range(1000, 1030))  # Reserved. No final-test runner in this pass.


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def check_validation_seeds(seeds) -> tuple[int, ...]:
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(VALIDATION_SEEDS):
        raise ValueError("Training and validation accept distinct reset seeds 0-49 only; test seeds are prohibited.")
    return seeds


def episode_split(episode_ends: np.ndarray, seed: int = 42,
                  train_fraction: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    if len(episode_ends) < 2 or not 0 < train_fraction < 1:
        raise ValueError("Need at least two episodes and a fraction strictly between 0 and 1.")
    order = np.random.default_rng(seed).permutation(len(episode_ends))
    n_train = min(len(order) - 1, max(1, int(len(order) * train_fraction)))
    return np.sort(order[:n_train]), np.sort(order[n_train:])


def save_normalizer(path: Path, normalizer: Normalizer) -> None:
    np.savez(path, **{name: getattr(normalizer, name) for name in
                     ("state_mean", "state_std", "action_mean", "action_std")})


def load_normalizer(path: Path) -> Normalizer:
    with np.load(path, allow_pickle=False) as values:
        return Normalizer(**{name: values[name] for name in values.files})


@dataclass
class PreparedData:
    train: PushtChunkDataset
    validation: PushtChunkDataset
    normalizer: Normalizer
    manifest: dict


def prepare_arrays(states, actions, episode_ends, *, chunk_size=8, split_seed=42) -> PreparedData:
    if (states.ndim != 2 or states.shape[1] != 5 or actions.shape != (len(states), 2)
            or len(episode_ends) < 2 or chunk_size < 1
            or episode_ends[-1] != len(states)
            or np.any(np.diff(np.r_[0, episode_ends]) <= 0)
            or not np.isfinite(states).all() or not np.isfinite(actions).all()):
        raise ValueError("Malformed state/action arrays or episode boundaries.")
    train_ids, val_ids = episode_split(episode_ends, split_seed)
    # searchsorted assigns each frame to its original, complete demonstration episode.
    frame_episode = np.searchsorted(episode_ends, np.arange(len(states)), side="right")
    train_frames = np.isin(frame_episode, train_ids)
    normalizer = Normalizer.from_data(states[train_frames], actions[train_frames])
    datasets = []
    for ids in (train_ids, val_ids):
        dataset = PushtChunkDataset(states, actions, episode_ends, chunk_size, normalizer)
        dataset.indices = dataset.indices[np.isin(frame_episode[dataset.indices], ids)]
        if len(dataset) == 0:
            raise ValueError("Each split needs at least one complete action chunk.")
        datasets.append(dataset)
    digest = hashlib.sha256()
    for array in (states, actions, episode_ends):
        digest.update(np.ascontiguousarray(array).tobytes())
    manifest = {
        "split_seed": split_seed, "train_fraction": 0.8, "chunk_size": chunk_size,
        "dataset_sha256": digest.hexdigest(), "frames": len(states),
        "state_shape": list(states.shape), "action_shape": list(actions.shape),
        "train_episode_ids": train_ids.tolist(), "validation_episode_ids": val_ids.tolist(),
        "train_episodes": len(train_ids), "validation_episodes": len(val_ids),
        "train_frames": int(train_frames.sum()), "validation_frames": int((~train_frames).sum()),
        "train_chunks": len(datasets[0]), "validation_chunks": len(datasets[1]),
        "observation_shape": [5], "chunk_shape": [chunk_size, 2],
        "normalization": "Berkeley feature-wise mean/std; all training frames once",
        "validation_reset_seeds": list(VALIDATION_SEEDS),
        "reserved_final_test_reset_seeds": list(FINAL_TEST_SEEDS),
    }
    return PreparedData(*datasets, normalizer, manifest)


def prepare_data(data_dir: Path, **kwargs) -> PreparedData:
    return prepare_arrays(*load_pusht_zarr(download_pusht(data_dir)), **kwargs)
