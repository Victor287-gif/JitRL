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
