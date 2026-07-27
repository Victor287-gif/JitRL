import json

from src.trajectory_consistent_replay import TrajectoryConsistentReplay
from trajectory_consistent_replay_diagnostic_temporal import (
    analyze_episode_file,
)


STATE_A = "Long anchored first reward room with shelves desk lamp doorway."
STATE_B = "Long anchored second reward room with stairs books rug window."
STATE_C = "Long anchored third reward room with cabinet map clock doorway."


def source_episode():
    return {
        "final_score": 10,
        "step_score_source": "llm_reflective",
        "evaluator_valid_steps": 4,
        "evaluator_fallback_reason": None,
        "steps": [
            {
                "step_num": 0,
                "state": STATE_A,
                "action": "north",
                "delta_score": 0,
            },
            {
                "step_num": 1,
                "state": STATE_B,
                "action": "open case",
                "delta_score": 5,
            },
            {
                "step_num": 2,
                "state": STATE_B,
                "action": "east",
                "delta_score": 0,
            },
            {
                "step_num": 3,
                "state": STATE_C,
                "action": "take prize",
                "delta_score": 5,
            },
        ],
    }


def test_temporal_cache_ignores_post_episode_record_replacement(tmp_path):
    source = source_episode()
    replay = TrajectoryConsistentReplay.from_episodes([source])
    terminals = {
        record.action: record
        for record in replay.records
        if record.distance_to_reward == 0
    }
    current_steps = []
    for index, action in enumerate(("open case", "take prize")):
        record = terminals[action]
        current_steps.append(
            {
                "step_num": index,
                "state": record.state_key,
                "action": action,
                "delta_score": 5,
                "replay_applied": True,
                "replay_record_id": record.record_id,
                "replay_reward_event_id": record.reward_event_id,
                "replay_source_episode": 0,
                "replay_distance_to_reward": 0,
                "replay_option_active": False,
                "replay_option_event_id": None,
                "replay_option_source_episode": None,
                "replay_option_previous_source_step": None,
                "replay_option_previous_distance": None,
                "replay_option_termination_reason": "reward_completed",
            }
        )
    current = {
        "final_score": 12,
        "step_score_source": "llm_reflective",
        "evaluator_valid_steps": 2,
        "evaluator_fallback_reason": None,
        "steps": current_steps,
    }
    path = tmp_path / "episodes.jsonl"
    path.write_text(
        json.dumps(source) + "\n" + json.dumps(current) + "\n",
        encoding="utf-8",
    )

    result = analyze_episode_file(path)

    assert result["progress_violations"] == []
    assert result["diagnostic_version"] == 3

