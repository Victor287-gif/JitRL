import sys
from unittest.mock import patch

from residual_coverage_pilot_runner import (
    PILOT_OUTPUT_PATH,
    SMOKE_OUTPUT_PATH,
    parse_residual_coverage_args,
)


def parse_with(argv):
    with patch.object(sys, "argv", argv):
        return parse_residual_coverage_args()


def test_formal_runner_locks_m3_configuration():
    args = parse_with(["residual_coverage_pilot_runner.py"])

    assert args.output_path == PILOT_OUTPUT_PATH
    assert args.eval_runs == 10
    assert args.seed == 0
    assert args.env_step_limit == 60
    assert args.llm_model == "qwen3-32b"
    assert args.eval_llm_model == "qwen3-32b"
    assert args.eval_max_tokens == 12000
    assert args.confidence_advantage is True
    assert args.confidence_prior_strength == 1.0
    assert args.residual_coverage_memory is True
    assert args.residual_kappa == 1.0
    assert args.residual_no_progress_horizon == 8


def test_smoke_output_is_separate_from_formal_archive():
    args = parse_with(
        [
            "residual_coverage_pilot_runner.py",
            "--paper_eval_runs",
            "1",
        ]
    )

    assert args.output_path == SMOKE_OUTPUT_PATH
    assert args.output_path != PILOT_OUTPUT_PATH
    assert args.eval_runs == 1
