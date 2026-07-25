import json

from residual_coverage_replay import analyze_episode_file


def episode(rows, final_score):
    steps = [
        {
            "step_num": index,
            "state": state,
            "action": action,
            "delta_score": delta,
            "llm_reasoning": reasoning,
        }
        for index, (state, action, delta, reasoning) in enumerate(rows)
    ]
    return {
        "final_score": final_score,
        "step_score_source": "llm_reflective",
        "evaluator_valid_steps": len(steps),
        "evaluator_fallback_reason": None,
        "steps": steps,
    }


def test_replay_reports_coverage_and_opening_key_priority(tmp_path):
    path = tmp_path / "episodes.jsonl"
    episodes = [
        episode(
            [
                (
                    "Lobby circulation desk attendant and ID card",
                    "give card id",
                    5,
                    "Receive the rare books key.",
                ),
                (
                    "Rare Books Room biography of Graham Nelson",
                    "take nelson",
                    5,
                    "Obtain Graham Nelson biography.",
                ),
            ],
            10,
        ),
        episode(
            [
                (
                    "Lobby circulation desk attendant and ID card",
                    "give attendant card",
                    5,
                    "Receive the rare books key.",
                )
            ],
            5,
        ),
    ]
    path.write_text(
        "".join(json.dumps(item) + "\n" for item in episodes),
        encoding="utf-8",
    )

    summary = analyze_episode_file(path)

    assert summary["valid_episodes"] == 2
    assert summary["achievement_count"] == 2
    opening_actions = summary["opening_target"]["successful_actions"]
    assert opening_actions["give card id"] == 1
    assert opening_actions["give attendant card"] == 1
