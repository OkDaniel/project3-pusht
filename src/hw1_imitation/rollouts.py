"""Shared rollout core extracted unchanged from the validated training evaluator.

Only guarded validation and frozen-only final entry points call this helper.
"""

from pathlib import Path
from time import perf_counter

import imageio.v2 as imageio
import numpy as np
import torch


@torch.no_grad()
def _evaluate_policy_core(model, normalizer, *, seeds, policy_seed=42,
                    flow_num_steps=10, video_dir: Path | None = None,
                    record_seeds=(), env_factory, frame_resize) -> dict:
    if not set(record_seeds) <= set(seeds) or (record_seeds and video_dir is None):
        raise ValueError("Recording needs an output directory and a subset of evaluation seeds.")
    start = perf_counter()
    previous_mode = model.training
    model.eval()
    device = next(model.parameters()).device
    episodes = []
    try:
        for seed in seeds:
            record = seed in record_seeds
            env = env_factory(record=record)
            writer = None
            try:
                observation, _ = env.reset(seed=seed)
                # Independent per-episode policy RNG: evaluation cannot perturb training noise.
                episode_policy_seed = policy_seed + seed
                generator = torch.Generator(device=device).manual_seed(episode_policy_seed)
                if record:
                    video_dir.mkdir(parents=True, exist_ok=True)
                    writer = imageio.get_writer(str(video_dir / f"seed_{seed}.mp4"),
                                               fps=10, codec="libx264", macro_block_size=1)
                    writer.append_data(frame_resize(env.render()))
                maximum = -float("inf")
                success, terminated, truncated = False, False, False
                length, calls, sampling_seconds = 0, 0, 0.0
                clipped_coordinates, coordinates = 0, 0
                episode_start = perf_counter()
                while not (terminated or truncated):
                    state = torch.as_tensor(normalizer.normalize_state(observation),
                                            dtype=torch.float32, device=device).unsqueeze(0)
                    sample_start = perf_counter()
                    prediction = model.sample_actions(state, num_steps=flow_num_steps,
                                                      generator=generator).cpu().numpy()[0]
                    sampling_seconds += perf_counter() - sample_start
                    if prediction.shape != (model.chunk_size, 2) or not np.isfinite(prediction).all():
                        raise ValueError("Policy returned an invalid chunk.")
                    actions = normalizer.denormalize_action(prediction)
                    clipped = np.clip(actions, env.action_space.low, env.action_space.high)
                    clipped_coordinates += int(np.count_nonzero(actions != clipped))
                    coordinates += actions.size
                    calls += 1
                    for action in clipped:
                        observation, reward, terminated, truncated, info = env.step(
                            action.astype(np.float32))
                        maximum = max(maximum, float(reward))
                        # Success is separate from reward; use the simulator's actual flag.
                        success = success or bool(info["is_success"])
                        length += 1
                        if writer is not None:
                            writer.append_data(frame_resize(env.render()))
                        if terminated or truncated:
                            break  # Never execute the rest of a chunk after done.
                episodes.append({
                    "reset_seed": seed, "policy_seed": episode_policy_seed,
                    "max_reward": maximum, "success": success, "length": length,
                    "terminated": bool(terminated), "truncated": bool(truncated),
                    "policy_calls": calls, "sampling_seconds": sampling_seconds,
                    "runtime_seconds": perf_counter() - episode_start,
                    "clipped_coordinate_fraction": clipped_coordinates / coordinates,
                    "recorded": record,
                })
            finally:
                if writer is not None:
                    writer.close()
                env.close()
    finally:
        model.train(previous_mode)
    rewards = [episode["max_reward"] for episode in episodes]
    return {
        "score_mean": float(np.mean(rewards)), "score_std": float(np.std(rewards, ddof=0)),
        "std_convention": "population (ddof=0)",
        "success_rate": float(np.mean([episode["success"] for episode in episodes])),
        "runtime_seconds": perf_counter() - start,
        "policy_seed_base": policy_seed, "flow_num_steps": flow_num_steps,
        "episodes": episodes,
    }
