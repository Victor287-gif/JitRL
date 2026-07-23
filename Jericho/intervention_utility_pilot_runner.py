"""Run the isolated 10-episode M2 intervention-utility Library pilot."""

from main import setup_multiprocessing_for_debug
from paper_library_runner import parse_paper_args
from src.evaluation import GameEvaluator


PILOT_OUTPUT_PATH = (
    "output/exp_m2_intervention_utility_qwen3_library_10"
)


def parse_intervention_utility_args():
    args = parse_paper_args()
    args.game_name = "library"
    args.output_path = PILOT_OUTPUT_PATH
    args.eval_runs = (
        args.paper_eval_runs
        if args.paper_eval_runs is not None
        else 10
    )
    args.seed = 0
    args.llm_model = "qwen3-32b"
    args.eval_llm_model = "qwen3-32b"
    args.eval_max_tokens = 12000
    args.confidence_mode = "verbalized"
    args.enable_cross_mem = True
    args.update_guiding_prompt = False
    args.confidence_advantage = True
    args.confidence_prior_strength = 1.0
    args.intervention_utility_gate = True
    args.utility_kappa = 1.0
    args.utility_prior_variance = 25.0
    args.utility_z = 1.0
    return args


if __name__ == "__main__":
    setup_multiprocessing_for_debug()
    parsed_args = parse_intervention_utility_args()
    results = GameEvaluator(parsed_args).run_evaluation()
    raise SystemExit(0 if results.get("success", False) else 1)
