import json

from trajectory_consistent_replay_diagnostic import analyze_episode_file


def step(
    index,
    *,
    applied=False,
    event=None,
    source_episode=None,
    source_step=None,
    distance=None,
    state=None,
    action=None,
):
    return {
        "step_num": index,
        "state": state or f"state {index}",
        "action": action or f"action {index}",
        "replay_applied": applied,
        "replay_option_active": applied,
        "replay_option_event_id": event,
        "replay_option_source_episode": source_episode,
        "replay_option_previous_source_step": source_step,
        "replay_option_previous_distance": distance,
        "replay_cooldown_remaining": 0,
        "replay_frontier_released": False,
    }


def write_episode(path, steps):
    item = {
        "final_score": 20,
        "step_score_source": "llm_reflective",
        "evaluator_valid_steps": len(steps),
        "evaluator_fallback_reason": None,
        "steps": steps,
    }
    path.write_text(json.dumps(item) + "\n", encoding="utf-8")


def test_diagnostic_accepts_strict_progress_and_counts_fields(tmp_path):
    path = tmp_path / "episodes.jsonl"
    steps = [
        step(
            0,
            applied=True,
            event="event-a",
            source_episode=1,
            source_step=4,
            distance=2,
            state="room a",
            action="north",
        ),
        step(
            1,
            applied=True,
            event="event-a",
            source_episode=1,
            source_step=5,
            distance=1,
            state="room b",
            action="up",
        ),
    ]
    write_episode(path, steps)

    result = analyze_episode_file(path)

    assert result["episode_count"] == 1
    assert result["evaluator_60_60_count"] == 0
    assert result["m5_diagnostic_steps"] == 2
    assert result["replay_applied_steps"] == 2
    assert result["progress_violations"] == []
    assert result["repeated_replay_pairs"] == []


def test_diagnostic_reports_non_descent_and_repeated_pair(tmp_path):
    path = tmp_path / "episodes.jsonl"
    steps = [
        step(
            0,
            applied=True,
            event="event-a",
            source_episode=1,
            source_step=4,
            distance=2,
            state="room a",
            action="north",
        ),
        step(
            1,
            applied=True,
            event="event-a",
            source_episode=1,
            source_step=4,
            distance=2,
            state="room a",
            action="north",
        ),
    ]
    write_episode(path, steps)

    result = analyze_episode_file(path)

    assert len(result["progress_violations"]) == 1
    assert len(result["repeated_replay_pairs"]) == 1

