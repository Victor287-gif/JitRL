from src.trajectory_consistent_replay import TrajectoryConsistentReplay
from src.verified_reward_suffix_replay import ReplayRecord, normalize_state


STATE_A = "Long anchored first room with shelves desk lamp and doorway."
STATE_B = "Long anchored second room with stairs table books and doorway."
STATE_C = "Long anchored third room with cabinet case rug and window."


def make_record(
    record_id,
    event,
    episode,
    step,
    distance,
    state,
    action,
    next_state,
    final_score=23,
):
    return ReplayRecord(
        record_id=record_id,
        reward_event_id=event,
        source_episode_index=episode,
        source_final_score=final_score,
        source_step_index=step,
        reward_step_index=step + distance,
        distance_to_reward=distance,
        reward=5,
        state_key=normalize_state(state),
        action=action,
        next_state_key=normalize_state(next_state),
        supporting_episode_ids={episode},
    )


def configured(*records):
    replay = TrajectoryConsistentReplay(cooldown_steps=3)
    replay.records = list(records)
    replay.valid_episode_count = len(
        {record.source_episode_index for record in records}
    )
    replay._build_index()
    replay._refresh_historical_frontier()
    replay.reset_episode()
    return replay


def test_global_tabu_prevents_replaying_same_state_action_pair():
    first = make_record(
        "first", "event-a", 1, 4, 1, STATE_A, "north", STATE_B
    )
    repeated = make_record(
        "repeat", "event-b", 2, 7, 1, STATE_A, "north", STATE_B
    )
    replay = configured(first, repeated)

    replay.mark_applied(
        replay.recommend(STATE_A, ["north"]),
        base_action="look",
    )
    replay._terminate_option("test_release", block=False, cooldown=False)

    assert replay.recommend(STATE_A, ["north"]) is None
    assert replay.pair_tabu_count == 1


def test_failed_option_enforces_three_m1_only_decisions():
    start = make_record(
        "start", "event-a", 1, 4, 2, STATE_A, "north", STATE_B
    )
    unrelated = make_record(
        "other", "event-b", 2, 8, 1, STATE_C, "west", STATE_B
    )
    replay = configured(start, unrelated)
    replay.mark_applied(
        replay.recommend(STATE_A, ["north"]),
        base_action="look",
    )

    assert replay.recommend(STATE_B, ["look"]) is None
    assert replay.cooldown_remaining == 3
    assert replay.recommend(STATE_C, ["west"]) is None
    assert replay.recommend(STATE_C, ["west"]) is None
    assert replay.recommend(STATE_C, ["west"]) is None
    assert replay.recommend(STATE_C, ["west"]).record_id == "other"
    assert replay.cooldown_decision_count == 3


def test_historical_frontier_releases_replay_for_rest_of_episode():
    terminal = make_record(
        "terminal",
        "event-a",
        1,
        6,
        0,
        STATE_A,
        "open case",
        STATE_B,
        final_score=5,
    )
    later = make_record(
        "later",
        "event-b",
        1,
        8,
        0,
        STATE_C,
        "take prize",
        STATE_B,
        final_score=5,
    )
    replay = configured(terminal, later)
    replay.mark_applied(
        replay.recommend(STATE_A, ["open case"]),
        base_action="look",
    )

    replay.observe_outcome(
        state=STATE_A,
        action="open case",
        delta_score=5,
    )

    assert replay.frontier_released is True
    assert replay.current_episode_score == 5
    assert replay.recommend(STATE_C, ["take prize"]) is None
    assert replay.diagnostic_snapshot()["replay_frontier_released"] is True

