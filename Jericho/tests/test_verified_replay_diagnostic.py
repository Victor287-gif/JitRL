import json

from verified_replay_diagnostic import analyze_episode_file


def episode(final_score, first_action):
    steps = [
        {
            "state": (
                "Lobby circulation desk with an attendant waiting beside "
                "the wooden counter."
            ),
            "action": first_action,
            "delta_score": 0,
            "replay_valid_actions": ["west", "give card id"],
        },
        {
            "state": (
                "The library lobby contains a circulation desk and several "
                "heavy doors."
            ),
            "action": "west",
            "delta_score": 0,
        },
        {
            "state": (
                "A busy computer lab hums with printers and a frustrated "
                "technician working nearby."
            ),
            "action": "ask technician about gate",
            "delta_score": 0,
        },
        {
            "state": (
                "The technician stands beside several printers and a "
                "closed technical reference manual."
            ),
            "action": "examine printers",
            "delta_score": 5,
        },
    ]
    return {
        "final_score": final_score,
        "step_score_source": "llm_reflective",
        "evaluator_valid_steps": len(steps),
        "evaluator_fallback_reason": None,
        "steps": steps,
    }


def test_diagnostic_reports_sequential_exact_replay_opportunities(
    tmp_path,
):
    path = tmp_path / "episodes.jsonl"
    items = [
        episode(21, "give card id"),
        episode(15, "west"),
    ]
    path.write_text(
        "".join(json.dumps(item) + "\n" for item in items),
        encoding="utf-8",
    )
    before = path.read_bytes()
    before_names = sorted(item.name for item in tmp_path.iterdir())

    result = analyze_episode_file(
        path,
        horizon=12,
        min_state_tokens=8,
    )

    assert result["valid_episode_count"] == 2
    assert result["compiled_record_count"] > 0
    assert result["anchored_exact_opportunities"] >= 1
    assert result["action_disagreements"] >= 1
    assert result["source_score_distribution"] == [15.0, 21.0]
    assert path.read_bytes() == before
    assert sorted(item.name for item in tmp_path.iterdir()) == before_names


def test_diagnostic_counts_excluded_zero_reward_self_loops(tmp_path):
    item = episode(21, "give card id")
    item["steps"][2]["state"] = item["steps"][3]["state"]
    path = tmp_path / "episodes.jsonl"
    path.write_text(json.dumps(item) + "\n", encoding="utf-8")

    result = analyze_episode_file(path)

    assert result["excluded_zero_reward_self_loops"] == 1
