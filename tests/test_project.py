"""Numerical invariants and short integration tests; no final-test resets."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from hw1_imitation.data import Normalizer, build_valid_indices
from hw1_imitation import evaluation
from hw1_imitation.model import FlowMatchingPolicy, MSEPolicy, flow_example
from hw1_imitation.protocol import (
    check_validation_seeds, load_normalizer, prepare_arrays, prepare_data, save_normalizer,
)
from hw1_imitation.train import TrainConfig, load_checkpoint, run_training, validation_loss


def synthetic_data():
    rng = np.random.default_rng(10)
    return prepare_arrays(rng.normal(size=(100, 5)).astype(np.float32),
                          rng.normal(size=(100, 2)).astype(np.float32), np.arange(10, 101, 10))


def test_episode_split_no_leakage_and_train_only_statistics():
    data = synthetic_data()
    ends = np.arange(10, 101, 10)
    manifest = data.manifest
    assert (manifest["train_episodes"], manifest["validation_episodes"]) == (8, 2)
    assert (len(data.train), len(data.validation)) == (24, 6)
    train_ids = set(manifest["train_episode_ids"])
    val_ids = set(manifest["validation_episode_ids"])
    assert not train_ids & val_ids
    assert train_ids | val_ids == set(range(10))
    for dataset, ids in ((data.train, train_ids), (data.validation, val_ids)):
        start_ids = np.searchsorted(ends, dataset.indices, side="right")
        end_ids = np.searchsorted(ends, dataset.indices + 7, side="right")
        np.testing.assert_array_equal(start_ids, end_ids)
        assert set(start_ids) <= ids
    assert not set(data.train.indices) & set(data.validation.indices)
    assert synthetic_data().manifest == manifest
    episode_ids = np.repeat(np.arange(10), 10)
    mask = np.isin(episode_ids, list(train_ids))
    np.testing.assert_allclose(data.normalizer.state_mean, data.train.states[mask].mean(0))
    # Changing validation frames alone cannot change train statistics or train chunks.
    states, actions = data.train.states.copy(), data.train.actions.copy()
    states[~mask] += 1000
    actions[~mask] -= 1000
    changed = prepare_arrays(states, actions, ends)
    np.testing.assert_array_equal(changed.normalizer.state_mean, data.normalizer.state_mean)
    np.testing.assert_array_equal(changed.normalizer.action_mean, data.normalizer.action_mean)
    torch.testing.assert_close(changed.train[0][1], data.train[0][1])


def test_boundary_cases():
    np.testing.assert_array_equal(build_valid_indices(np.array([3, 11, 20]), 8), [3, 11, 12])
    for seeds in ((), (0, 0), (50,), (1000,)):
        with pytest.raises(ValueError):
            check_validation_seeds(seeds)


def test_normalization_roundtrip_and_persistence(tmp_path):
    data = synthetic_data()
    norm = data.normalizer
    state, action = data.train[0]
    assert state.shape == (5,) and action.shape == (8, 2)
    raw = data.train.actions[data.train.indices[0]:data.train.indices[0] + 8]
    np.testing.assert_allclose(norm.denormalize_action(action.numpy()), raw, atol=3e-7)
    raw_state = data.train.states[data.train.indices[0]]
    np.testing.assert_allclose(state.numpy() * norm.state_std + norm.state_mean, raw_state, atol=3e-7)
    save_normalizer(tmp_path / "norm.npz", norm)
    loaded = load_normalizer(tmp_path / "norm.npz")
    np.testing.assert_array_equal(loaded.action_std, norm.action_std)
    constant = Normalizer.from_data(np.ones((10, 5)), np.ones((10, 2)))
    assert np.isfinite(constant.normalize_state(np.ones(5))).all()


def test_model_shapes_losses_and_gradients():
    torch.manual_seed(42)
    state, action = torch.randn(7, 5), torch.randn(7, 8, 2)
    for model, input_dim in ((MSEPolicy(), 5), (FlowMatchingPolicy(), 22)):
        assert model.net[0].in_features == input_dim
        assert [layer.out_features for layer in model.net if isinstance(layer, nn.Linear)] == [
            128, 128, 128, 16]
        assert model.sample_actions(state).shape == (7, 8, 2)
        loss = model.compute_loss(state, action)
        assert loss.ndim == 0 and torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    mse = MSEPolicy()
    for parameter in mse.parameters():
        nn.init.zeros_(parameter)
    assert mse.compute_loss(state, torch.ones_like(action)).item() == pytest.approx(1.0)


def test_flow_endpoints_velocity_and_loss_scaling():
    actions, noise = torch.randn(4, 8, 2), torch.randn(4, 8, 2)
    zero, velocity = flow_example(actions, noise, torch.zeros(4))
    one, _ = flow_example(actions, noise, torch.ones(4))
    mid, _ = flow_example(actions, noise, torch.full((4,), 0.5))
    torch.testing.assert_close(zero, noise)
    torch.testing.assert_close(one, actions)
    torch.testing.assert_close(mid, (actions + noise) / 2)
    torch.testing.assert_close(velocity, actions - noise)
    assert velocity.shape == actions.shape
    flow = FlowMatchingPolicy()
    for parameter in flow.parameters():
        nn.init.zeros_(parameter)
    generator = torch.Generator().manual_seed(9)
    expected_noise = torch.randn(actions.shape, generator=generator)
    expected = (actions - expected_noise).square().mean()
    actual = flow.compute_loss(torch.zeros(4, 5), actions,
                               generator=torch.Generator().manual_seed(9))
    torch.testing.assert_close(actual, expected)


def test_euler_times_fixed_observation_and_fresh_noise():
    class ConstantVelocity(FlowMatchingPolicy):
        def __init__(self):
            super().__init__()
            self.times = []
            self.states = []

        def forward(self, state, noisy_chunk, tau):
            self.times.append(tau.clone())
            self.states.append(state.clone())
            return torch.full_like(noisy_chunk, 2.0)

    model = ConstantVelocity()
    state = torch.randn(3, 5)
    initial = torch.randn((3, 8, 2), generator=torch.Generator().manual_seed(42))
    result = model.sample_actions(state, generator=torch.Generator().manual_seed(42))
    torch.testing.assert_close(result, initial + 2)
    assert len(model.times) == 10
    for n, (time, observation) in enumerate(zip(model.times, model.states, strict=True)):
        torch.testing.assert_close(time, torch.full((3,), n / 10))
        torch.testing.assert_close(observation, state)
    generator = torch.Generator().manual_seed(3)
    a = model.sample_actions(state, generator=generator)
    b = model.sample_actions(state, generator=generator)
    assert not torch.equal(a, b)
    with pytest.raises(ValueError):
        model.sample_actions(state, num_steps=0)


@pytest.mark.parametrize("finish", ["terminated", "truncated"])
def test_evaluation_chunk_execution_clipping_score_and_done(monkeypatch, finish):
    class FakeEnv:
        action_space = type("Space", (), {"low": np.zeros(2), "high": np.full(2, 512)})()

        def __init__(self):
            self.calls = 0
            self.closed = False

        def reset(self, *, seed):
            return np.ones(5), {}

        def step(self, action):
            self.calls += 1
            assert self.calls <= 10
            assert action.dtype == np.float32
            np.testing.assert_array_equal(action, [0, 512])
            reward = 0.8 if self.calls == 2 else 0.2
            return (np.full(5, self.calls + 1), reward,
                    self.calls == 10 and finish == "terminated",
                    self.calls == 10 and finish == "truncated", {"is_success": self.calls == 10})

        def render(self):
            raise AssertionError("Routine evaluation must not render.")

        def close(self):
            self.closed = True

    class FakePolicy(MSEPolicy):
        def __init__(self):
            super().__init__()
            self.observations = []

        def sample_actions(self, state, **kwargs):
            self.observations.append(state.clone())
            return torch.tensor([[[-1000., 1000.]] * 8])

    env = FakeEnv()
    monkeypatch.setattr(evaluation, "make_env", lambda **kwargs: env)
    policy = FakePolicy()
    norm = Normalizer(np.ones(5), np.full(5, 2), np.full(2, 100), np.full(2, 2))
    result = evaluation.evaluate_policy(policy, norm, seeds=(0,))
    episode = result["episodes"][0]
    assert env.closed and env.calls == 10 and episode["policy_calls"] == 2
    assert episode[finish] and result["score_mean"] == pytest.approx(0.8)
    assert result["success_rate"] == 1
    torch.testing.assert_close(policy.observations[0], torch.zeros(1, 5))
    torch.testing.assert_close(policy.observations[1], torch.full((1, 5), 4.0))
    assert policy.training  # Original training mode restored.


def test_real_dataset_invariants():
    if not Path("data/pusht/pusht_cchi_v7_replay.zarr").exists():
        pytest.skip("Download the real dataset before running dataset integration checks.")
    data = prepare_data(Path("data"))
    ends = np.asarray(__import__("zarr").open("data/pusht/pusht_cchi_v7_replay.zarr",
                                             mode="r")["meta"]["episode_ends"][:])
    assert data.train.normalizer is data.validation.normalizer
    assert len(data.train) + len(data.validation) == len(build_valid_indices(ends, 8))
    for dataset in (data.train, data.validation):
        np.testing.assert_array_equal(np.searchsorted(ends, dataset.indices, side="right"),
                                      np.searchsorted(ends, dataset.indices + 7, side="right"))


def test_real_environment_reset_step_render():
    env = evaluation.make_env(record=True)
    try:
        obs, _ = env.reset(seed=0)
        again, _ = env.reset(seed=0)
        np.testing.assert_array_equal(obs, again)
        assert obs.shape == (5,)
        next_obs, reward, terminated, truncated, info = env.step(np.array([256, 256], np.float32))
        assert next_obs.shape == (5,) and np.isfinite(next_obs).all()
        assert 0 <= reward <= 1 and "is_success" in info
        frame = env.render()
        assert frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8
    finally:
        env.close()


def test_stochastic_rollouts_repeat_and_do_not_change_training_rng():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = FlowMatchingPolicy()
    normalizer = Normalizer(np.zeros(5), np.ones(5), np.full(2, 256), np.full(2, 64))
    rng_before = torch.get_rng_state().clone()
    first = evaluation.evaluate_policy(model, normalizer, seeds=(0,), policy_seed=42)
    second = evaluation.evaluate_policy(model, normalizer, seeds=(0,), policy_seed=42)
    assert torch.equal(torch.get_rng_state(), rng_before)
    for key in ("max_reward", "success", "length", "terminated", "truncated", "policy_seed"):
        assert first["episodes"][0][key] == second["episodes"][0][key]


@pytest.mark.parametrize("policy_type", ["mse", "flow"])
def test_training_smoke_and_checkpoint_reload(tmp_path, monkeypatch, policy_type):
    import hw1_imitation.train as train
    data = synthetic_data()
    monkeypatch.setattr(train, "prepare_data", lambda *args, **kwargs: data)
    directory = tmp_path / policy_type
    config = TrainConfig(output_dir=directory, policy_type=policy_type, num_steps=5,
                         batch_size=8, log_interval=5, eval_interval=0)
    summary = run_training(config)
    assert summary["num_steps"] == 5 and summary["training_seconds"] > 0
    assert (directory / "metrics.csv").stat().st_size > 100
    model, normalizer, checkpoint = load_checkpoint(directory / "last.pt")
    assert checkpoint["step"] == 5
    loader = DataLoader(data.validation, batch_size=6)
    value = validation_loss(model, loader, 1729)
    assert value == pytest.approx(summary["last_validation_loss"], abs=1e-6)
    assert validation_loss(model, loader, 1729) == value
    assert model.sample_actions(data.train[0][0][None]).shape == (1, 8, 2)
    np.testing.assert_array_equal(normalizer.action_std, data.normalizer.action_std)
    # Same seed, split, and budget reproduce learned parameters exactly on this CPU.
    config.output_dir = tmp_path / f"{policy_type}_repeat"
    repeat = run_training(config)
    repeated_model, _, _ = load_checkpoint(config.output_dir / "last.pt")
    assert repeat["last_validation_loss"] == summary["last_validation_loss"]
    for original, repeated in zip(model.parameters(), repeated_model.parameters(), strict=True):
        assert torch.equal(original, repeated)
