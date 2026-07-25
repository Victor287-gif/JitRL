import json

import pytest

from src.residual_coverage import ResidualCoverageMemory


def make_episode(final_score, rows, *, source="llm_reflective", valid_steps=None):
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
        "step_score_source": source,
        "evaluator_valid_steps": (
            len(steps) if valid_steps is None else valid_steps
        ),
        "evaluator_fallback_reason": None,
        "steps": steps,
    }


def archive_with_key_and_book(*, gamma=0.5, no_progress_horizon=8):
    return ResidualCoverageMemory.from_episodes(
        [
            make_episode(
                10,
                [
                    (
                        "Lobby circulation desk attendant. You carry an ID card.",
                        "give card id",
                        5,
                        "The attendant gives the rare books room key.",
                    ),
                    (
                        "Rare Books Room. A biography of Graham Nelson is here.",
                        "take nelson",
                        5,
                        "The player obtains the Graham Nelson biography.",
                    ),
                ],
            ),
            make_episode(
                5,
                [
                    (
                        "Computer Lab with a bank of printers.",
                        "examine printers",
                        5,
                        "The player finds the Encyclopedia Frobozzica.",
                    )
                ],
            ),
        ],
        gamma=gamma,
        no_progress_horizon=no_progress_horizon,
    )


def achievement_id_for_action(memory, action):
    for achievement_id, prototype in memory.achievements.items():
        if action in prototype.successful_actions:
            return achievement_id
    raise AssertionError(f"missing achievement action: {action}")


def test_extracts_only_positive_environment_achievements():
    archive = ResidualCoverageMemory.from_episodes(
        [
            make_episode(
                5,
                [
                    ("Lobby", "west", 0, "Reflectively useful route."),
                    (
                        "Rare Books Room biography of Graham Nelson",
                        "take nelson",
                        5,
                        "Obtains the book.",
                    ),
                ],
            )
        ],
        gamma=0.5,
    )

    assert len(archive.achievements) == 1
    assert next(iter(archive.achievements.values())).reward == 5


def test_rejects_invalid_reflective_episode():
    archive = ResidualCoverageMemory.from_episodes(
        [
            make_episode(
                5,
                [("Lobby", "give card id", 5, "Gets the key.")],
                valid_steps=0,
            )
        ]
    )

    assert archive.achievements == {}


def test_merges_semantic_action_aliases_in_same_reward_context():
    archive = ResidualCoverageMemory.from_episodes(
        [
            make_episode(
                5,
                [
                    (
                        "Rare Books Room biography of Graham Nelson",
                        "take nelson",
                        5,
                        "Take the Graham Nelson biography.",
                    )
                ],
            ),
            make_episode(
                5,
                [
                    (
                        "Rare Books Room biography of Graham Nelson",
                        "take graham",
                        5,
                        "Take Graham Nelson biography.",
                    )
                ],
            ),
        ],
        gamma=0.5,
    )

    assert len(archive.achievements) == 1
    prototype = next(iter(archive.achievements.values()))
    assert prototype.supporting_episode_ids == {0, 1}
    assert set(prototype.successful_actions) == {"take nelson", "take graham"}


def test_does_not_merge_ambiguous_same_reward_events():
    archive = ResidualCoverageMemory.from_episodes(
        [
            make_episode(
                5,
                [
                    (
                        "Lobby circulation attendant",
                        "give card id",
                        5,
                        "Receive a rare room key.",
                    )
                ],
            ),
            make_episode(
                5,
                [
                    (
                        "Computer Lab printers",
                        "examine printers",
                        5,
                        "Find an encyclopedia.",
                    )
                ],
            ),
        ],
        gamma=0.5,
    )

    assert len(archive.achievements) == 2


def test_support_is_deduplicated_by_episode():
    archive = ResidualCoverageMemory.from_episodes(
        [
            make_episode(
                10,
                [
                    (
                        "Computer Lab printers",
                        "examine printers",
                        5,
                        "Find the encyclopedia.",
                    ),
                    (
                        "Computer Lab printers",
                        "examine printers",
                        5,
                        "Find the encyclopedia.",
                    ),
                ],
            )
        ]
    )

    prototype = next(iter(archive.achievements.values()))
    assert prototype.supporting_episode_ids == {0}


def test_completed_achievement_is_removed_from_candidates():
    memory = archive_with_key_and_book()
    key_id = achievement_id_for_action(memory, "give card id")

    memory.mark_completed(key_id)

    assert key_id not in {
        item.achievement_id for item in memory.unfinished()
    }


def test_fast_contextual_target_wins_deterministically():
    memory = archive_with_key_and_book()

    target = memory.select_target(
        current_state="Lobby circulation desk attendant and ID card",
        current_score=0,
        step_count=0,
    )

    assert "give card id" in target.successful_actions


def test_target_stays_locked_until_completion():
    memory = archive_with_key_and_book()

    first = memory.select_target("Lobby circulation attendant", 0, 0)
    second = memory.select_target("Ground Floor Stacks", 0, 1)

    assert second.achievement_id == first.achievement_id


def test_target_times_out_and_enters_cooldown():
    memory = archive_with_key_and_book(no_progress_horizon=2)
    first = memory.select_target("Lobby circulation attendant", 0, 0)

    memory.observe_no_progress()
    memory.observe_no_progress()
    second = memory.select_target("Lobby circulation attendant", 0, 2)

    assert first.achievement_id in memory.cooldown_achievement_ids
    assert second is None or second.achievement_id != first.achievement_id


def test_positive_live_reward_completes_matching_target():
    memory = archive_with_key_and_book()
    key_id = achievement_id_for_action(memory, "give card id")
    memory.select_target("Lobby circulation attendant", 0, 0)

    event = memory.observe_reward(
        state="Lobby circulation attendant and ID card",
        action="give card id",
        delta_score=5,
        step_index=0,
    )

    assert event["target_completed_this_step"] is True
    assert key_id in memory.completed_achievement_ids
    assert memory.current_target_id is None


def test_immediate_target_action_gets_full_reward():
    memory = archive_with_key_and_book()
    key_id = achievement_id_for_action(memory, "give card id")

    assert memory.target_return(0, 0, key_id) == 5.0


def test_earlier_route_action_is_distance_discounted():
    memory = ResidualCoverageMemory.from_episodes(
        [
            make_episode(
                5,
                [
                    ("Lobby", "west", 0, "Begin a route."),
                    ("Stacks", "east", 0, "Return to the lobby."),
                    (
                        "Lobby circulation attendant",
                        "give card id",
                        5,
                        "Receive the rare room key.",
                    ),
                ],
            )
        ],
        gamma=0.5,
    )
    key_id = achievement_id_for_action(memory, "give card id")

    assert memory.target_return(0, 0, key_id) == 1.25


def test_unrelated_episode_gets_zero_target_return():
    memory = archive_with_key_and_book()
    key_id = achievement_id_for_action(memory, "give card id")

    assert memory.target_return(1, 0, key_id) == 0.0


def test_condition_retrieval_preserves_shape_and_replaces_return():
    memory = archive_with_key_and_book()
    key_id = achievement_id_for_action(memory, "give card id")
    retrieved = [
        (
            0.99,
            100.0,
            {
                "episode_number": 1,
                "step_index": 0,
                "action": "give card id",
                "discounted_reward": 100.0,
            },
        )
    ]

    conditioned = memory.condition_retrieval(retrieved, key_id)

    similarity, discounted, row = conditioned[0]
    assert similarity == 0.99
    assert discounted == 5.0
    assert row["discounted_reward"] == 5.0
    assert row["target_conditioned_return"] == 5.0
    assert row["target_historical_distance"] == 0


def test_archive_json_round_trip(tmp_path):
    memory = archive_with_key_and_book()
    path = tmp_path / "achievement_archive.json"

    memory.save(path)
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["version"] == 1
    assert len(payload["achievements"]) == len(memory.achievements)
