from verified_replay_pilot_runner import parse_verified_replay_args


def test_formal_runner_locks_m4_configuration():
    args = parse_verified_replay_args(
        ["verified_replay_pilot_runner.py"]
    )

    assert args.output_path == (
        "output/exp_m4_verified_reward_suffix_replay_qwen3_library_10"
    )
    assert args.eval_runs == 10
    assert args.seed == 0
    assert args.confidence_advantage is True
    assert args.confidence_prior_strength == 1.0
    assert args.verified_reward_suffix_replay is True
    assert args.verified_replay_horizon == 12
    assert args.verified_replay_min_state_tokens == 8


def test_smoke_runs_two_episodes_in_separate_output():
    args = parse_verified_replay_args(
        [
            "verified_replay_pilot_runner.py",
            "--paper_eval_runs",
            "2",
        ]
    )

    assert args.output_path.endswith("_smoke")
    assert args.eval_runs == 2
