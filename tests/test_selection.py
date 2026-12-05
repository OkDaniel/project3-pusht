"""Checkpoint selection, numerical tolerance, and validation seed checks."""

import pytest

from hw1_imitation.protocol import check_validation_seeds
from hw1_imitation.reproducibility import compare_evaluations
from hw1_imitation.selection import is_better_checkpoint
from hw1_imitation.train import TrainConfig, run_training


def test_reload_tolerance_only_allows_machine_precision_reward_rounding():
    import copy
    original = {"score_mean": 0.5, "score_std": 0.0, "success_rate": 0.0,
                "episodes": [{"reset_seed": 0, "policy_seed": 42, "max_reward": 0.5,
                              "success": False, "length": 300, "terminated": False,
                              "truncated": True, "policy_calls": 38,
                              "clipped_coordinate_fraction": 0.0}]}
    repeated = copy.deepcopy(original)
    repeated["score_mean"] += 4e-16
    repeated["episodes"][0]["max_reward"] += 4e-16
    assert compare_evaluations(original, repeated)["discrete_outcomes_exactly_reproduced"]
    repeated["episodes"][0]["length"] = 299
    with pytest.raises(AssertionError):
        compare_evaluations(original, repeated)
    repeated = copy.deepcopy(original)
    repeated["episodes"][0]["max_reward"] += 1e-6
    with pytest.raises(AssertionError):
        compare_evaluations(original, repeated)


def test_selection_reward_then_loss_then_earlier():
    incumbent = {"score_mean": 0.5, "validation_loss": 0.1, "step": 2000}
    assert is_better_checkpoint({"score_mean": 0.6, "validation_loss": 0.9, "step": 4000}, incumbent)
    assert not is_better_checkpoint({"score_mean": 0.4, "validation_loss": 0.01, "step": 4000}, incumbent)
    assert is_better_checkpoint({"score_mean": 0.5, "validation_loss": 0.09, "step": 4000}, incumbent)
    assert not is_better_checkpoint({"score_mean": 0.5, "validation_loss": 0.11, "step": 4000}, incumbent)
    assert not is_better_checkpoint({**incumbent, "step": 4000}, incumbent)
    assert is_better_checkpoint({**incumbent, "step": 1000}, incumbent)
    with pytest.raises(ValueError):
        is_better_checkpoint({"score_mean": float("nan"), "validation_loss": 0.1, "step": 2}, incumbent)


def test_expanded_validation_and_test_seed_protection(tmp_path):
    assert check_validation_seeds(tuple(range(50))) == tuple(range(50))
    assert check_validation_seeds((10, 49)) == (10, 49)
    for seed in range(1000, 1030):
        with pytest.raises(ValueError):
            run_training(TrainConfig(output_dir=tmp_path / str(seed), num_steps=1,
                                     eval_seeds=(0, seed)))
        assert not (tmp_path / str(seed)).exists()
