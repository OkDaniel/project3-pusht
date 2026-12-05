"""Berkeley simulator/chunk protocol adapted for explicit seeds and local metrics."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import gym_pusht  # noqa: E402,F401
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from hw1_imitation.protocol import VALIDATION_SEEDS, check_validation_seeds  # noqa: E402

ENV_ID = "gym_pusht/PushT-v0"


def make_env(*, record=False):
    return gym.make(ENV_ID, obs_type="state", render_mode="rgb_array" if record else None)


def resize_frame(frame, size=(256, 256)):
    """Same PIL resizing utility as Berkeley, without a W&B dependency."""
    from PIL import Image
    return np.asarray(Image.fromarray(frame).resize(size, resample=Image.Resampling.BILINEAR))


@torch.no_grad()
def evaluate_policy(model, normalizer, *, seeds=VALIDATION_SEEDS, policy_seed=42,
                    flow_num_steps=10, video_dir: Path | None = None,
                    record_seeds=()) -> dict:
    """Validation-only entry point; final-test seeds remain prohibited."""
    from hw1_imitation.rollouts import _evaluate_policy_core
    seeds = check_validation_seeds(seeds)
    return _evaluate_policy_core(
        model, normalizer, seeds=seeds, policy_seed=policy_seed,
        flow_num_steps=flow_num_steps, video_dir=video_dir, record_seeds=record_seeds,
        env_factory=make_env, frame_resize=resize_frame)
