import math

from src.intervention_utility import estimate_intervention_utility


def _row(similarity, episode, action, score, final_score):
    return (
        similarity,
        0.0,
        {
            "action": action,
            "similarity": similarity,
            "episode_number": episode,
            "episode_final_score": final_score,
            "step": {"score": score},
        },
    )


def test_positive_lower_bound_accepts_memory():
    result = estimate_intervention_utility(
        [
            _row(0.99, 1, "open case", 10, 26),
            _row(0.99, 2, "go west", 10, 14),
        ],
        base_action="go west",
        memory_action="open case",
        step_count=10,
        retrieval_threshold=0.95,
        prior_variance=1.0,
    )

    assert result["utility_lcb"] > 0
    assert result["gate_decision"] == "accept_memory"


def test_negative_upper_bound_rejects_memory():
    result = estimate_intervention_utility(
        [
            _row(0.99, 1, "open case", 10, 12),
            _row(0.99, 2, "go west", 10, 26),
        ],
        base_action="go west",
        memory_action="open case",
        step_count=10,
        retrieval_threshold=0.95,
        prior_variance=1.0,
    )

    assert result["utility_ucb"] < 0
    assert result["gate_decision"] == "reject_memory"


def test_single_sided_evidence_falls_back_to_m1():
    result = estimate_intervention_utility(
        [_row(0.99, 1, "open case", 10, 26)],
        base_action="go west",
        memory_action="open case",
        step_count=10,
        retrieval_threshold=0.95,
    )

    assert result["gate_decision"] == "fallback_m1"
    assert result["matched_base_episodes"] == []
    assert result["matched_memory_episodes"] == [1]


def test_deduplicates_episode_and_removes_cross_arm_overlap():
    result = estimate_intervention_utility(
        [
            _row(0.99, 1, "open case", 10, 26),
            _row(0.97, 1, "open case", 8, 26),
            _row(0.98, 1, "go west", 10, 14),
            _row(0.99, 2, "go west", 10, 14),
        ],
        base_action="go west",
        memory_action="open case",
        step_count=10,
        retrieval_threshold=0.95,
    )

    assert result["matched_memory_episodes"] == []
    assert result["matched_base_episodes"] == [2]
    assert result["gate_decision"] == "fallback_m1"


def test_ignores_invalid_and_below_threshold_samples():
    result = estimate_intervention_utility(
        [
            _row(0.70, 1, "open case", 10, 26),
            _row(0.99, 2, "open case", math.nan, 26),
            _row(0.99, 3, "go west", 10, 14),
        ],
        base_action="go west",
        memory_action="open case",
        step_count=0,
        retrieval_threshold=0.95,
    )

    assert result["matched_memory_episodes"] == []
    assert result["matched_base_episodes"] == [3]
    assert result["gate_decision"] == "fallback_m1"
