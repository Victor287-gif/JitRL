"""Run the isolated M4 verified reward-suffix replay Library pilot."""

from __future__ import annotations

import sys

from main import setup_multiprocessing_for_debug
from paper_library_runner import parse_paper_args
from src.evaluation import GameEvaluator


FORMAL_OUTPUT_PATH = (
    "output/exp_m4_verified_reward_suffix_replay_qwen3_library_10"
)
SMOKE_OUTPUT_PATH = (
    "output/exp_m4_verified_reward_suffix_replay_qwen3_library_smoke"
)


def parse_verified_replay_args(argv=None):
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
    setup_multiprocessing_for_debug()
    parsed_args = parse_verified_replay_args()
    results = GameEvaluator(parsed_args).run_evaluation()
    raise SystemExit(0 if results.get("success", False) else 1)
