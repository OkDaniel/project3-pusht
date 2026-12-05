"""Validation reload checks allow only machine-precision geometric reward rounding."""

import math

REWARD_ATOL = 1e-12


def compare_evaluations(original: dict, repeated: dict) -> dict:
    """Scores are floating geometry; seed maps and all discrete outcomes stay exact."""
    for key in ("score_mean", "score_std"):
        assert math.isclose(original[key], repeated[key], rel_tol=0.0, abs_tol=REWARD_ATOL), key
    assert original["success_rate"] == repeated["success_rate"]
    assert len(original["episodes"]) == len(repeated["episodes"])
    reward_differences = []
    for before, after in zip(original["episodes"], repeated["episodes"], strict=True):
        difference = abs(before["max_reward"] - after["max_reward"])
        assert difference <= REWARD_ATOL, (before["reset_seed"], difference)
        reward_differences.append(difference)
        for key in ("reset_seed", "policy_seed", "success", "length", "terminated", "truncated",
                    "policy_calls", "clipped_coordinate_fraction"):
            assert before[key] == after[key], (before["reset_seed"], key)
    return {"reward_absolute_tolerance": REWARD_ATOL,
            "max_episode_reward_absolute_difference": max(reward_differences, default=0.0),
            "mean_score_absolute_difference": abs(original["score_mean"] - repeated["score_mean"]),
            "discrete_outcomes_exactly_reproduced": True}
