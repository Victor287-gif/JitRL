from src.trajectory_consistent_replay import (
    TrajectoryConsistentReplay,
)
from src.verified_reward_suffix_replay import ReplayRecord, normalize_state


def record(
    record_id,
    event_id,
    episode_index,
    source_step,
    distance,
    state,
    action,
    next_state,
    final_score=20,
):
    return ReplayRecord(
        record_id=record_id,
        reward_event_id=event_id,
        source_episode_index=episode_index,
        source_final_score=final_score,
        source_step_index=source_step,
        reward_step_index=source_step + distance,
        distance_to_reward=distance,
        reward=5,
        state_key=normalize_state(state),
        action=action,
        next_state_key=normalize_state(next_state),
        supporting_episode_ids={episode_index},
    )


def replay_with(*records):
    replay = TrajectoryConsistentReplay()
    replay.records = list(records)
    replay._build_index()
    replay.reset_episode()
    return replay


FIRST = "Long anchored first room with shelves desk lamp and doorway."
SECOND = "Long anchored second room with stairs table books and doorway."
THIRD = "Long anchored third room with cabinet case rug and window."


def test_active_option_locks_event_and_source_episode():
    start = record(
        "start", "event-a", 1, 4, 2, FIRST, "north", SECOND
    )
    continuation = record(
        "continue", "event-a", 1, 5, 1, SECOND, "up", THIRD
    )
    tempting_other = record(
        "other",
        "event-b",
        9,
        30,
        0,
        SECOND,
        "south",
        THIRD,
        final_score=30,
    )
    replay = replay_with(start, continuation, tempting_other)

    selected = replay.recommend(FIRST, ["north"])
    replay.mark_applied(selected, base_action="look")
    selected = replay.recommend(SECOND, ["up", "south"])

    assert selected.record_id == "continue"
    assert replay.active_option_key == ("event-a", 1)


def test_active_option_requires_strict_potential_descent():
    start = record(
        "start", "event-a", 1, 4, 2, FIRST, "north", SECOND
    )
    flat = record(
        "flat", "event-a", 1, 5, 2, SECOND, "up", THIRD
    )
    replay = replay_with(start, flat)

    replay.mark_applied(
        replay.recommend(FIRST, ["north"]),
        base_action="look",
    )

    assert replay.recommend(SECOND, ["up"]) is None
    assert ("event-a", 1) in replay.blocked_option_keys
    assert replay.last_option_termination_reason == "no_potential_descent"


def test_active_option_requires_forward_source_time():
    start = record(
        "start", "event-a", 1, 4, 2, FIRST, "north", SECOND
    )
    backwards = record(
        "backwards", "event-a", 1, 3, 1, SECOND, "up", THIRD
    )
    replay = replay_with(start, backwards)

    replay.mark_applied(
        replay.recommend(FIRST, ["north"]),
        base_action="look",
    )

    assert replay.recommend(SECOND, ["up"]) is None
    assert replay.last_option_termination_reason == "no_forward_progress"


def test_state_revisit_terminates_active_option():
    start = record(
        "start", "event-a", 1, 4, 2, FIRST, "north", SECOND
    )
    continuation = record(
        "continue", "event-a", 1, 5, 1, SECOND, "south", FIRST
    )
    terminal = record(
        "terminal", "event-a", 1, 6, 0, FIRST, "open case", THIRD
    )
    replay = replay_with(start, continuation, terminal)

    replay.mark_applied(
        replay.recommend(FIRST, ["north"]),
        base_action="look",
    )
    replay.mark_applied(
        replay.recommend(SECOND, ["south"]),
        base_action="look",
    )

    assert replay.recommend(FIRST, ["open case"]) is None
    assert replay.last_option_termination_reason == "state_revisit"
    assert replay.option_failure_count == 1


def test_reward_completion_terminates_without_failure():
    terminal = record(
        "terminal",
        "event-a",
        1,
        6,
        0,
        FIRST,
        "open case",
        THIRD,
    )
    replay = replay_with(terminal)
    replay.mark_applied(
        replay.recommend(FIRST, ["open case"]),
        base_action="look",
    )

    result = replay.observe_outcome(
        state=FIRST,
        action="open case",
        delta_score=5,
    )

    assert result["event_completed"] is True
    assert replay.active_option_key is None
    assert replay.option_completion_count == 1
    assert replay.option_failure_count == 0
    assert replay.last_option_termination_reason == "reward_completed"


def test_diagnostic_snapshot_exposes_progress_contract():
    start = record(
        "start", "event-a", 1, 4, 2, FIRST, "north", SECOND
    )
    replay = replay_with(start)
    replay.mark_applied(
        replay.recommend(FIRST, ["north"]),
        base_action="look",
    )

    snapshot = replay.diagnostic_snapshot()

    assert snapshot["replay_option_active"] is True
    assert snapshot["replay_option_event_id"] == "event-a"
    assert snapshot["replay_option_source_episode"] == 1
    assert snapshot["replay_option_previous_source_step"] == 4
    assert snapshot["replay_option_previous_distance"] == 2
    assert snapshot["replay_option_progress_verified"] is True
