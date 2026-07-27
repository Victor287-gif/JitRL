from trajectory_consistent_replay_extend20_runner import (
    TARGET_TOTAL_EPISODES,
    extension_episode_indices,
)


def test_extension_preserves_first_ten_and_runs_seeds_10_through_19():
    assert TARGET_TOTAL_EPISODES == 20
    assert extension_episode_indices(10) == list(range(10, 20))


def test_extension_is_noop_after_twenty_valid_episodes():
    assert extension_episode_indices(20) == []

