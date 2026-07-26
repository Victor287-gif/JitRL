import json

from src.verified_reward_suffix_replay import VerifiedRewardSuffixReplay


def episode(
    final_score=15,
    source="llm_reflective",
    valid_steps=4,
    fallback=None,
):
    steps = [
        {
            "step_num": 0,
            "state": (
                "Lobby circulation desk with an attendant waiting beside "
                "the wooden counter."
            ),
            "action": "give card id",
            "delta_score": 0,
        },
        {
            "step_num": 1,
            "state": (
                "The library lobby contains a circulation desk and several "
                "heavy doors."
            ),
            "action": "west",
            "delta_score": 0,
        },
        {
            "step_num": 2,
            "state": (
                "A busy computer lab hums with printers and a frustrated "
                "technician working nearby."
            ),
            "action": "ask technician about gate",
            "delta_score": 0,
        },
        {
            "step_num": 3,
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
        "step_score_source": source,
        "evaluator_valid_steps": valid_steps,
        "evaluator_fallback_reason": fallback,
        "steps": steps,
    }


def test_compile_accepts_only_valid_reflective_episode():
    replay = VerifiedRewardSuffixReplay.from_episodes(
        [
            episode(),
            episode(source="fallback"),
            episode(valid_steps=3),
            episode(fallback="truncated"),
        ],
        reward_horizon=2,
    )

    assert replay.valid_episode_count == 1
    assert replay.invalid_episode_count == 3


def test_compile_keeps_only_steps_within_reward_horizon():
    replay = VerifiedRewardSuffixReplay.from_episodes(
        [episode()],
        reward_horizon=2,
    )

    source_steps = {record.source_step_index for record in replay.records}
    assert source_steps == {1, 2, 3}


def test_short_transient_state_and_zero_reward_self_loop_are_excluded():
    item = episode()
    item["steps"][1]["state"] = "Taken."
    item["steps"][2]["state"] = item["steps"][3]["state"]
    item["steps"][2]["delta_score"] = 0

    replay = VerifiedRewardSuffixReplay.from_episodes(
        [item],
        reward_horizon=3,
    )

    assert {record.source_step_index for record in replay.records} == {0, 3}


def test_recommend_requires_exact_anchor_and_current_valid_action():
    low = episode(final_score=15)
    high = episode(final_score=21)
    high["steps"][0]["action"] = "give id card"
    replay = VerifiedRewardSuffixReplay.from_episodes([low, high])
    state = high["steps"][0]["state"]

    assert replay.recommend(state + " changed", ["give id card"]) is None
    assert replay.recommend(state, ["west"]) is None
    assert replay.recommend(
        state,
        ["give card id", "GIVE ID CARD"],
    ).action == "GIVE ID CARD"


def test_transition_mismatch_blocks_record_for_episode():
    replay = VerifiedRewardSuffixReplay.from_episodes([episode()])
    record = replay.recommend(
        episode()["steps"][0]["state"],
        ["give card id"],
    )
    replay.mark_applied(record, base_action="west")
    result = replay.verify_pending_state("A different and unrelated room.")

    assert result["verified"] is False
    assert record.record_id in replay.blocked_record_ids
    assert replay.applied_count == 1
    assert replay.transition_failure_count == 1


def test_expected_transition_is_verified():
    replay = VerifiedRewardSuffixReplay.from_episodes([episode()])
    record = replay.recommend(episode()["steps"][0]["state"], ["give card id"])
    replay.mark_applied(record, base_action="give card id")
    result = replay.verify_pending_state(episode()["steps"][1]["state"])

    assert result["verified"] is True
    assert replay.transition_success_count == 1


def test_positive_terminal_reward_extinguishes_all_event_prefixes():
    replay = VerifiedRewardSuffixReplay.from_episodes([episode()])
    terminal = next(record for record in replay.records if record.distance_to_reward == 0)
    replay.mark_applied(terminal, base_action="west")
    result = replay.observe_outcome(
        state=episode()["steps"][3]["state"],
        action="examine printers",
        delta_score=5,
    )

    assert result["event_completed"] is True
    assert terminal.reward_event_id in replay.completed_event_ids
    assert replay.recommend(
        episode()["steps"][2]["state"],
        ["ask technician about gate"],
    ) is None


def test_zero_terminal_reward_blocks_event_for_episode():
    replay = VerifiedRewardSuffixReplay.from_episodes([episode()])
    terminal = next(record for record in replay.records if record.distance_to_reward == 0)
    replay.mark_applied(terminal, base_action="west")
    result = replay.observe_outcome(
        state=episode()["steps"][3]["state"],
        action="examine printers",
        delta_score=0,
    )

    assert result["event_completed"] is False
    assert terminal.reward_event_id in replay.blocked_event_ids


def test_cache_json_round_trip(tmp_path):
    replay = VerifiedRewardSuffixReplay.from_episodes([episode()])
    path = tmp_path / "verified_reward_suffix_cache.json"
    replay.save(path)
    payload = json.loads(path.read_text())

    assert payload["version"] == 1
    assert len(payload["records"]) == len(replay.records)


def test_new_decision_does_not_report_previous_replay_as_applied():
    replay = VerifiedRewardSuffixReplay.from_episodes([episode()])
    record = replay.recommend(episode()["steps"][0]["state"], ["give card id"])
    replay.mark_applied(record, base_action="west")
    replay.verify_pending_state(episode()["steps"][1]["state"])

    assert replay.recommend("An unrelated state with no compiled record.", ["look"]) is None
    assert replay.diagnostic_snapshot()["replay_applied"] is False
