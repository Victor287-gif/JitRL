"""Run the isolated M5 progress-contracted replay Library pilot."""

from __future__ import annotations

import sys

from main import setup_multiprocessing_for_debug
from paper_library_runner import parse_paper_args
from src import cross_episode_memory, jitrl_agent
from src.evaluation import GameEvaluator
from src.trajectory_consistent_replay import TrajectoryConsistentReplay


FORMAL_OUTPUT_PATH = (
    "output/exp_m5_trajectory_consistent_replay_qwen3_library_10"
)
SMOKE_OUTPUT_PATH = (
    "output/exp_m5_trajectory_consistent_replay_qwen3_library_smoke"
)

M5_STEP_DIAGNOSTIC_FIELDS = (
    "replay_option_active",
    "replay_option_event_id",
    "replay_option_source_episode",
    "replay_option_previous_source_step",
    "replay_option_previous_distance",
    "replay_option_progress_verified",
    "replay_option_termination_reason",
    "replay_option_start_count",
    "replay_option_completion_count",
    "replay_option_failure_count",
    "replay_option_blocked_count",
    "replay_pair_tabu_count",
    "replay_cooldown_remaining",
    "replay_cooldown_decisions",
    "replay_current_score",
    "replay_historical_frontier",
    "replay_frontier_released",
)


def install_m5_runtime() -> None:
    """Install M5 only inside the dedicated runner process."""
    jitrl_agent.VerifiedRewardSuffixReplay = TrajectoryConsistentReplay
    existing = cross_episode_memory.M4_STEP_DIAGNOSTIC_FIELDS
    cross_episode_memory.M4_STEP_DIAGNOSTIC_FIELDS = existing + tuple(
        field for field in M5_STEP_DIAGNOSTIC_FIELDS
        if field not in existing
    )


def parse_trajectory_replay_args(argv=None):
    original_argv = sys.argv
    if argv is not None:
        sys.argv = list(argv)
    try:
        args = parse_paper_args()
    finally:
        sys.argv = original_argv

    requested_runs = args.paper_eval_runs
    args.game_name = "library"
    args.seed = 0
    args.llm_model = "qwen3-32b"
    args.eval_llm_model = "qwen3-32b"
    args.eval_max_tokens = 12000
    args.confidence_mode = "verbalized"
    args.enable_cross_mem = True
    args.update_guiding_prompt = False
    args.confidence_advantage = True
    args.confidence_prior_strength = 1.0
    args.verified_reward_suffix_replay = True
    args.verified_replay_horizon = 12
    args.verified_replay_min_state_tokens = 8

    if requested_runs is None:
        args.output_path = FORMAL_OUTPUT_PATH
        args.eval_runs = 10
    else:
        args.output_path = SMOKE_OUTPUT_PATH
        args.eval_runs = requested_runs
    return args


if __name__ == "__main__":
    install_m5_runtime()
    setup_multiprocessing_for_debug()
    parsed_args = parse_trajectory_replay_args()
    results = GameEvaluator(parsed_args).run_evaluation()
    raise SystemExit(0 if results.get("success", False) else 1)

