"""Run the Library benchmark with the Jericho settings reported in JitRL."""

from main import parse_args, setup_multiprocessing_for_debug
from src.evaluation import GameEvaluator


def parse_paper_args():
    args = parse_args()
    args.env_step_limit = 60
    args.eval_runs = args.paper_eval_runs if args.paper_eval_runs is not None else 50
    args.top_actions = 3
    args.llm_temperature = 0.8
    args.gamma = 0.5
    args.retrieval_top_k = 10
    args.retrieval_threshold = 0.95
    args.exploration_rate = 0.65
    args.exploration_alpha = 5.0
    args.paper_faithful_policy = True
    args.policy_beta = 1.0
    return args


if __name__ == "__main__":
    setup_multiprocessing_for_debug()
    parsed_args = parse_paper_args()
    results = GameEvaluator(parsed_args).run_evaluation()
    raise SystemExit(0 if results.get("success", False) else 1)
