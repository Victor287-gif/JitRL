"""Run an isolated 10-episode RAPM Library pilot."""

import os

import src.evaluation as evaluation_module
from main import setup_multiprocessing_for_debug
from paper_library_runner import parse_paper_args
from src.rapm_agent import RapmJitRLAgent


RAPM_OUTPUT_PATH = "output/exp_rapm_qwen3_library_10"


def ensure_fresh_output(path):
    if os.path.isdir(path) and os.listdir(path):
        raise RuntimeError(f"RAPM output directory is not empty: {path}")


def install_rapm_agent():
    evaluation_module.JitRLAgent = RapmJitRLAgent
    return evaluation_module.JitRLAgent


def parse_rapm_args():
    args = parse_paper_args()
    args.game_name = "library"
    args.output_path = RAPM_OUTPUT_PATH
    args.eval_runs = 10
    args.seed = 0
    args.llm_model = "qwen3-32b"
    args.eval_llm_model = "qwen3-32b"
    args.eval_max_tokens = 12000
    args.confidence_mode = "verbalized"
    args.enable_cross_mem = True
    args.update_guiding_prompt = False
    return args


if __name__ == "__main__":
    setup_multiprocessing_for_debug()
    parsed_args = parse_rapm_args()
    ensure_fresh_output(parsed_args.output_path)
    install_rapm_agent()
    results = evaluation_module.GameEvaluator(parsed_args).run_evaluation()
    raise SystemExit(0 if results.get("success", False) else 1)
