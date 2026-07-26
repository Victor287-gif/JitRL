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
                "A computer lab hums with printers and a frustrated "
                "technician nearby."
            ),
            "action": "ask technician about gate",
            "delta_score": 0,
        },
        {
            "step_num": 3,
            "state": (
                "The technician stands beside several printers and a "
                "closed manual."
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
