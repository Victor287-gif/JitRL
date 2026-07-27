from src import cross_episode_memory, jitrl_agent
from src.trajectory_consistent_replay import TrajectoryConsistentReplay
from trajectory_consistent_replay_pilot_runner import (
    M5_STEP_DIAGNOSTIC_FIELDS,
    install_m5_runtime,
    parse_trajectory_replay_args,
)


def test_formal_runner_locks_m5_configuration():
    args = parse_trajectory_replay_args(
        ["trajectory_consistent_replay_pilot_runner.py"]
    )

    assert args.output_path == (
        "output/exp_m5_trajectory_consistent_replay_qwen3_library_10"
    )
    assert args.eval_runs == 10
    assert args.seed == 0
    assert args.confidence_advantage is True
    assert args.confidence_prior_strength == 1.0
    assert args.verified_reward_suffix_replay is True
    assert args.verified_replay_horizon == 12
    assert args.verified_replay_min_state_tokens == 8


def test_smoke_runs_two_episodes_in_separate_output():
    args = parse_trajectory_replay_args(
        [
            "trajectory_consistent_replay_pilot_runner.py",
            "--paper_eval_runs",
            "2",
        ]
    )

    assert args.output_path.endswith("_smoke")
    assert args.eval_runs == 2


def test_runtime_install_isolatedly_replaces_replay_and_extends_fields():
    original_class = jitrl_agent.VerifiedRewardSuffixReplay
    original_fields = cross_episode_memory.M4_STEP_DIAGNOSTIC_FIELDS
    try:
        install_m5_runtime()
        install_m5_runtime()

        assert (
            jitrl_agent.VerifiedRewardSuffixReplay
            is TrajectoryConsistentReplay
        )
        for field in M5_STEP_DIAGNOSTIC_FIELDS:
            assert (
                cross_episode_memory.M4_STEP_DIAGNOSTIC_FIELDS.count(field)
                == 1
            )
    finally:
        jitrl_agent.VerifiedRewardSuffixReplay = original_class
        cross_episode_memory.M4_STEP_DIAGNOSTIC_FIELDS = original_fields

