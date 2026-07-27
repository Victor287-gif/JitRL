import json

from trajectory_consistent_replay_resume_runner import (
    load_valid_scores,
    remaining_episode_indices,
)


def episode(score, *, valid=True):
    return {
        "final_score": score,
        "steps": [{"step_num": index} for index in range(60)],
        "step_score_source": (
            "llm_reflective" if valid else "fallback"
        ),
        "evaluator_valid_steps": 60,
        "evaluator_fallback_reason": None,
    }


def test_resume_loads_only_complete_reflective_episodes(tmp_path):
    path = tmp_path / "episodes.jsonl"
    items = [episode(13), episode(16), episode(2, valid=False)]
    path.write_text(
        "".join(json.dumps(item) + "\n" for item in items),
        encoding="utf-8",
    )

    assert load_valid_scores(path) == [13.0, 16.0]


def test_resume_continues_with_seed_aligned_episode_indices():
    assert remaining_episode_indices(3, 10) == list(range(3, 10))
    assert remaining_episode_indices(10, 10) == []

