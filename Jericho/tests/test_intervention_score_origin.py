from src.intervention_utility import estimate_intervention_utility


def _row(episode, action, score_after, score_before, final_score):
    return (
        1.0,
        0.0,
        {
            "action": action,
            "similarity": 1.0,
            "episode_number": episode,
            "episode_final_score": final_score,
            "step": {
                "score": score_after,
                "score_before_action": score_before,
            },
        },
    )


def test_intervention_gain_starts_before_the_action():
    result = estimate_intervention_utility(
        [
            _row(1, "base", score_after=9, score_before=2, final_score=10),
            _row(2, "memory", score_after=9, score_before=8, final_score=10),
        ],
        base_action="base",
        memory_action="memory",
        step_count=0,
        retrieval_threshold=0.9,
        kappa=0,
        prior_variance=0,
        z_value=0,
    )

    assert result["utility_raw"] == -6
